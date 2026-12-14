from typing import List, Dict, Optional, Tuple
from collections import deque
from sqlalchemy.orm import Session
from models import Location, LocationAdjacency

class CampusNavigator:
    """Finds shortest indoor walking paths between locations using the location_adjacency graph."""
    def __init__(self, db: Session):
        self.db = db

    def build_graph(self) -> Dict[int, List[int]]:
        """Loads all location_adjacency edges into an adjacency list for graph search."""
        adj_records = self.db.query(LocationAdjacency).all()
        graph: Dict[int, List[int]] = {}
        for r in adj_records:
            if r.location_id not in graph:
                graph[r.location_id] = []
            graph[r.location_id].append(r.adjacent_location_id)
        return graph

    def find_shortest_path(self, start_id: int, goal_id: int) -> Optional[List[int]]:
        """Runs Breadth-First Search (BFS) to find the shortest list of location IDs from start to goal."""
        if start_id == goal_id:
            return [start_id]

        graph = self.build_graph()
        queue = deque([[start_id]])
        visited = set([start_id])

        while queue:
            path = queue.popleft()
            node = path[-1]

            for neighbor in graph.get(node, []):
                if neighbor == goal_id:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])

        return None

    def get_route_details(self, start_id: int, goal_id: int) -> Dict:
        """Builds full step names, estimated total distance, and ETA for the planned route."""
        path_ids = self.find_shortest_path(start_id, goal_id)
        if not path_ids:
            # Fallback path if graph has isolated nodes
            path_ids = [start_id, goal_id]

        locations = {loc.location_id: loc for loc in self.db.query(Location).filter(Location.location_id.in_(path_ids)).all()}
        steps = []
        for lid in path_ids:
            loc = locations.get(lid)
            steps.append({
                "location_id": lid,
                "name": loc.name if loc else f"Location {lid}",
                "type": loc.location_type if loc else "ROOM"
            })

        total_hops = max(1, len(path_ids) - 1)
        estimated_distance_m = total_hops * 25  # ~25m per hallway corridor segment
        avg_speed_mps = 0.60
        eta_seconds = int(estimated_distance_m / avg_speed_mps)

        return {
            "path_ids": path_ids,
            "steps": steps,
            "total_distance_m": estimated_distance_m,
            "avg_speed_mps": avg_speed_mps,
            "eta_seconds": eta_seconds,
            "eta_formatted": f"{eta_seconds // 60}:{eta_seconds % 60:02d}"
        }
