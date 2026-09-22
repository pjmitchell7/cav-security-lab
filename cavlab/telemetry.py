"""Small measurements collected without image sensors."""

import math


def proximity(ego, actors):
    """Find the nearest vehicle and a radial closing-time estimate."""
    place = ego.get_location()
    velocity = ego.get_velocity()
    best = None
    for other in actors:
        if other.id == ego.id or not other.is_alive:
            continue
        their_place = other.get_location()
        dx = their_place.x - place.x
        dy = their_place.y - place.y
        gap = math.hypot(dx, dy)
        if gap < 1e-6:
            closing_time = 0.0
        else:
            their_velocity = other.get_velocity()
            closing_speed = ((velocity.x - their_velocity.x) * dx +
                             (velocity.y - their_velocity.y) * dy) / gap
            closing_time = gap / closing_speed if closing_speed > 0.1 else None
        if best is None or gap < best["distance_m"]:
            best = {"actor_id": other.id, "distance_m": round(gap, 3),
                    "radial_ttc_s": round(closing_time, 3) if closing_time is not None else None}
    return best


def sample(world, ego):
    position = ego.get_location()
    velocity = ego.get_velocity()
    waypoint = world.get_map().get_waypoint(position, project_to_road=True)
    road_gap = None
    road_lane = False
    if waypoint is not None:
        center = waypoint.transform.location
        road_gap = math.hypot(position.x - center.x, position.y - center.y)
        road_lane = road_gap <= waypoint.lane_width / 2 + 0.75
    nearby = proximity(ego, world.get_actors().filter("vehicle.*"))
    return {
        "sim_time_s": round(world.get_snapshot().timestamp.elapsed_seconds, 3),
        "actor_id": ego.id,
        "x": round(position.x, 3), "y": round(position.y, 3), "z": round(position.z, 3),
        "speed_kmh": round(3.6 * math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2), 3),
        "road_lane": road_lane,
        "lane_center_gap_m": round(road_gap, 3) if road_gap is not None else None,
        "nearest_vehicle": nearby,
    }
