from collections import deque
from itertools import combinations
from multiprocessing import Pool, cpu_count
from typing import Optional, Sequence

import libsumo as traci
from sumolib.net import readNet

from facade.logger.network_logger import Message, NetworkLogger


class Net:
    def __init__(self, net_config: str, poisson_generators_edges=None, cpu_scale: int = 1):
        if poisson_generators_edges is None:
            poisson_generators_edges = []
        self.__CPU_SCALE = cpu_scale
        self.__sumolib_net = readNet(net_config)
        self.__tls_ids = [
            tls.getID()
            for tls in self.__sumolib_net.getTrafficLights()
        ]
        self.__validate_traffic_lights()
        self.__network_logger = NetworkLogger()
        self.__nodes = [node.getID() for node in self.__sumolib_net.getNodes()]
        self.__edges = [edge.getID() for edge in self.__sumolib_net.getEdges(withInternal=False)]
        self.__edges_length = {edge.getID(): edge.getLength() for edge in self.__sumolib_net.getEdges(
            withInternal=False)}
        self.__extreme_edges = self.__find_extreme_edges()
        self.__network_logger.print_graph_info(len(self.__edges), len(self.__nodes))
        self.__graph = self.__make_graph()
        self.__poisson_generators_to_nodes, self.__poisson_generators_from_nodes, self.__poisson_generators_edges = (
            [], [], [])
        self.__turned_on_traffic_lights_ids, self.__traffic_lights_groups, self.__remain_tls = [], [], []
        self.__routes_from_edges: dict[str, dict[str, list[str]]] = {}
        self.__routes_from_nodes: dict[str, dict[str, list[str]]] = {}
        self.__poisson_generators_edges = poisson_generators_edges
        self.__routes = {}

    def __validate_traffic_lights(self) -> None:
        """
        Validate the assumption used by this project:

            traffic_light_id == controlled_junction_id

        Every traffic light must control exactly one junction, and that
        junction ID must be equal to the traffic light ID.

        Joined traffic lights, which control multiple junctions, are
        intentionally rejected because the rest of Net treats TLS IDs
        as node IDs.
        """
        invalid_tls = []
        for tls in self.__sumolib_net.getTrafficLights():
            tls_id = tls.getID()
            controlled_junctions = {
                connection[0].getEdge().getToNode().getID()
                for connection in tls.getConnections()
            }
            if controlled_junctions != {tls_id}:
                invalid_tls.append(
                    {
                        "tls_id": tls_id,
                        "controlled_junctions": sorted(controlled_junctions),
                    }
                )
        if invalid_tls:
            raise ValueError(
                "The project requires every traffic light to control exactly "
                "one junction whose ID is equal to the traffic light ID. "
                f"Invalid traffic lights: {invalid_tls}"
            )

    @classmethod
    def _initialize_dijkstra_worker(cls, graph: dict[str, tuple[float, list[str]]]) -> None:
        cls._dijkstra_graph = graph

    @classmethod
    def _dijkstra_from_edge(cls, start_id: str) -> tuple[str, dict[str, list[str]]]:
        from heapq import heappop, heappush

        graph = cls._dijkstra_graph
        if start_id not in graph:
            return start_id, {}

        distances = {start_id: graph[start_id][0]}
        predecessors: dict[str, str] = {}
        queue = [(distances[start_id], start_id)]
        routes: dict[str, list[str]] = {}
        while queue:
            distance, edge_id = heappop(queue)
            if distance != distances[edge_id]:
                continue

            if edge_id == start_id:
                routes[edge_id] = [edge_id]
            else:
                routes[edge_id] = routes[predecessors[edge_id]] + [edge_id]

            for next_id in graph[edge_id][1]:
                next_distance = distance + graph[next_id][0]
                if next_distance < distances.get(next_id, float("inf")):
                    distances[next_id] = next_distance
                    predecessors[next_id] = edge_id
                    heappush(queue, (next_distance, next_id))

        return start_id, routes

    def parallel_find_edge_routes(self) -> None:
        """Return the shortest paths between edge IDs, including both endpoints."""
        start_edges = list(dict.fromkeys(self.__poisson_generators_edges))
        if not start_edges:
            return

        for edge_id in start_edges:
            self.__sumolib_net.getEdge(edge_id)
        graph = {
            edge.getID(): (
                edge.getLength(),
                [next_edge.getID() for next_edge in edge.getAllowedOutgoing("passenger")],
            )
            for edge in self.__sumolib_net.getEdges(withInternal=False)
            if edge.allows("passenger")
        }
        self.__network_logger.init_progress_bar(Message.find_all_routes, len(start_edges))
        try:
            worker_count = min(len(start_edges), max(1, cpu_count() * self.__CPU_SCALE))
            with Pool(worker_count, initializer=Net._initialize_dijkstra_worker,
                      initargs=(graph,), maxtasksperchild=1) as pool:
                for edge_id, paths in pool.imap_unordered(Net._dijkstra_from_edge, start_edges, chunksize=1):
                    self.__routes[edge_id] = paths
                    self.__network_logger.step_progress_bar()
        finally:
            self.__network_logger.destroy_progress_bar()

    def turn_off_traffic_lights(self, turned_off_traffic_lights: list[str]) -> None:
        for off_traffic_light_id in turned_off_traffic_lights:
            traci.trafficlight.setProgram(off_traffic_light_id, "off")
        for traffic_light_id in traci.trafficlight.getIDList():
            is_on_traffic_light = True
            for off_traffic_light_id in turned_off_traffic_lights:
                if traffic_light_id == off_traffic_light_id:
                    is_on_traffic_light = False
                    break
            if is_on_traffic_light:
                self.__turned_on_traffic_lights_ids.append(traffic_light_id)

    def __make_graph(self) -> dict[str, dict[str, str]]:
        graph = {}
        self.__network_logger.init_progress_bar(Message.init_incidence_matrix, len(self.__edges))
        for edge in self.__edges:
            self.__network_logger.step_progress_bar()
            node_1 = self.__sumolib_net.getEdge(edge).getFromNode().getID()
            node_2 = self.__sumolib_net.getEdge(edge).getToNode().getID()
            if node_1 in graph:
                graph[node_1][node_2] = edge
            else:
                value = {node_2: edge}
                graph[node_1] = value
        self.__network_logger.destroy_progress_bar()
        return graph

    def __find_clear_edges(self) -> list[str]:
        clear_edges = []
        for edge in self.__edges:
            if ":" not in edge:
                clear_edges.append(edge)
        return clear_edges

    def __find_clear_nodes(self) -> list[str]:
        clear_nodes = []
        for node in self.__nodes:
            if ":" not in node:
                clear_nodes.append(node)
        return clear_nodes

    def __find_extreme_edges(self) -> list[str]:
        extreme_edges = []
        for node in self.__sumolib_net.getNodes():
            outgoing = node.getOutgoing()
            if len(outgoing) == 1:
                extreme_edges.append(outgoing[0].getID())
        return extreme_edges

    def __traffic_light_distances(self, lights: set[str]) -> dict[str, dict[str, int]]:
        """Count hops through all junctions, treating either direction as one road."""
        neighbors = {node: set() for node in self.__nodes}
        for source, destinations in self.__graph.items():
            for destination in destinations:
                neighbors[source].add(destination)
                neighbors[destination].add(source)

        light_distances = {}
        for start in lights:
            distances = {start: 0}
            queue = deque([start])
            while queue:
                current = queue.popleft()
                for neighbor in neighbors[current]:
                    if neighbor not in distances:
                        distances[neighbor] = distances[current] + 1
                        queue.append(neighbor)
            light_distances[start] = {node: hops for node, hops in distances.items() if node in lights}
        return light_distances

    @staticmethod
    def __cluster_component(
            lights: list[str], distances: dict[str, dict[str, int]]
    ) -> tuple[list[list[str]], list[str]]:
        """Build quartets and refine their membership, including any leftover lights."""
        group_size = 4

        def cost(group: Sequence[str]) -> int:
            # The partial group represents static lights. Penalize long gaps within quartets.
            if len(group) < group_size:
                return 0
            return sum(distances[a][b] ** 2 for a, b in combinations(group, 2))

        groups = []
        remaining = sorted(lights)
        while len(remaining) >= group_size:
            candidates = (
                sorted(remaining, key=distances[center].__getitem__)[:group_size]
                for center in remaining
            )
            group = min(candidates, key=cost)
            groups.append(group)
            remaining = [light for light in remaining if light not in group]
        if remaining:
            groups.append(remaining)

        # Repartition two groups at a time. Each accepted split strictly reduces total cost.
        improved = True
        while improved:
            improved = False
            for i, j in combinations(range(len(groups)), 2):
                combined = groups[i] + groups[j]
                best_cost = cost(groups[i]) + cost(groups[j])
                for quartet in combinations(combined, group_size):
                    other = [light for light in combined if light not in quartet]
                    score = cost(quartet) + cost(other)
                    if score < best_cost:
                        groups[i], groups[j] = list(quartet), other
                        best_cost = score
                        improved = True
        # A partial group stays last even when its membership changes.
        static_lights = groups.pop() if remaining else []
        return groups, static_lights

    def make_traffic_lights_groups(self) -> None:
        """Assign active lights to disjoint groups of four within each connected component."""
        remaining = set(self.__turned_on_traffic_lights_ids)
        distances = self.__traffic_light_distances(remaining)
        groups = []
        static_lights = []
        while remaining:
            component = list(distances[min(remaining)])
            remaining.difference_update(component)
            component_groups, leftovers = self.__cluster_component(component, distances)
            groups.extend(component_groups)
            static_lights.extend(leftovers)
        self.__traffic_lights_groups = groups
        self.__remain_tls = sorted(static_lights)

    def get_graph(self) -> dict[str, dict[str, str]]:
        return self.__graph

    def get_extreme_edges(self) -> list[str]:
        return self.__extreme_edges

    def get_nodes(self) -> list[str]:
        return self.__nodes

    def get_edges(self) -> list[str]:
        return self.__edges

    def get_route(self, start_edge, end_edge):
        return self.__routes[start_edge][end_edge]

    def get_poisson_generators_edges(self) -> list[str]:
        return self.__poisson_generators_edges

    def get_poisson_generators_to_nodes(self) -> list[str]:
        return self.__poisson_generators_to_nodes

    def get_poisson_generators_from_nodes(self) -> list[str]:
        return self.__poisson_generators_from_nodes

    def get_path_length_in_meters(self, path: list[str]) -> int:
        length_meters = 0
        for edge in path:
            length_meters += self.__edges_length[edge]
        return length_meters

    @staticmethod
    def get_path_length_in_edges(path: list[str]) -> int:
        return len(path)

    def get_sumolib_net(self):
        return self.__sumolib_net

    def get_turned_on_traffic_lights_ids(self) -> list[str]:
        return self.__turned_on_traffic_lights_ids

    def get_traffic_lights_groups(self) -> list[list[str]]:
        return self.__traffic_lights_groups

    def get_remain_tls(self) -> list[str]:
        return self.__remain_tls

    def get_routes_from_node(self, node_id: str) -> dict[str, list[str]]:
        return self.__routes_from_nodes[node_id]

    def get_routes_from_edge(self, edge_id: str) -> dict[str, list[str]]:
        return self.__routes_from_edges[edge_id]

    def get_number_of_lanes(self) -> str:
        edge = self.__edges[0]
        return traci.edge.getLaneNumber(edge)
