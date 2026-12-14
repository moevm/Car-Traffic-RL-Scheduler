from dataclasses import dataclass


@dataclass
class RouteData:
    route_id: str
    path: list[str]
    length_meters: float


@dataclass
class SimulationParams:
    DURATION: int
    INIT_DELAY: int
    ITERATIONS: int
    PART_OF_THE_PATH: float
    CHECK_TIME: int
    CPU_SCALE: int
    intensities: list[float]
    poisson_generators_edges: list[str]
    turned_off_traffic_lights: list[str]


@dataclass
class NodePair:
    node_from: str
    node_to: str
