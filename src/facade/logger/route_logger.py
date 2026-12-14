from facade.logger.logger import Logger, Message
from prettytable import PrettyTable


class RouteLogger(Logger):
    def __init__(self):
        super().__init__("[RouteInfo]")

    def print_routes_data_info(self, message: Message, destination_counts: dict[str, int]) -> None:
        print(f"{self._logger_type} {message.value}")
        table = PrettyTable()
        table.field_names = ["Destination edge ID", "Number of routes"]
        for edge_id, count in destination_counts.items():
            table.add_row([edge_id, count])
        print(f"{table}\n")
