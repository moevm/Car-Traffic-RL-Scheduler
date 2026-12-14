import random

from facade.structures import RouteData
from facade.net import Net


class RouteGenerator:
    def __init__(self, net: Net):
        self.__net = net
        self.__route_counter = 0
        self.__destination_counts = dict.fromkeys(net.get_edges(), 0)

    def make_routes(self, start_edges: list[str] | None = None) -> list[RouteData]:
        """Prepare one transport record per departure, defaulting to the extreme edges."""
        if start_edges is None:
            start_edges = self.__net.get_extreme_edges()
        routes = []
        edges = self.__net.get_edges()
        for start_edge in start_edges:
            end_edge = random.choice(edges)
            while end_edge == start_edge:
                end_edge = random.choice(edges)
            path = self.__net.get_route(start_edge, end_edge)
            routes.append(RouteData(
                route_id=str(self.__route_counter),
                path=path,
                length_meters=self.__net.get_path_length_in_meters(path),
            ))
            self.__route_counter += 1
        for route in routes:
            self.__destination_counts[route.path[-1]] += 1
        return routes

    def get_destination_counts(self) -> dict[str, int]:
        return self.__destination_counts.copy()
