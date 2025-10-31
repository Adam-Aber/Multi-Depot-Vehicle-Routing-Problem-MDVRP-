"""
VibeCoders - Fixed Cost Minimization Solver v414
=================================================
Enhanced version of v412 with aggressive fixed cost reduction:

KEY OPTIMIZATIONS FOR FIXED COST REDUCTION:
1. Aggressive multi-order packing (3-7 orders per vehicle)
2. Vehicle cost efficiency ranking (prefer cheaper vehicles)
3. Enhanced multi-pass route consolidation
4. Order clustering by proximity for better packing
5. Delayed vehicle allocation (exhaust existing routes first)
6. Post-2opt consolidation pass

Goal: Minimize number of vehicles used → Minimize total fixed cost
"""

from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict, deque
import math
import random
import time
from robin_logistics import LogisticsEnvironment

BIG = 1_000_000.0
TIME_LIMIT = 18 * 60  # 18 minutes

# ============================================================================
# PATHFINDING
# ============================================================================

def find_shortest_path(start: int, end: int, adj_list: Dict) -> Optional[List[int]]:
    """BFS shortest path."""
    if start == end:
        return [start]

    start, end = int(start), int(end)
    visited = {start}
    queue = deque([start])
    parents = {start: None}

    while queue:
        curr = queue.popleft()
        neighbors = adj_list.get(curr) or adj_list.get(str(curr), [])

        for neighbor in neighbors:
            try:
                neighbor = int(neighbor)
            except:
                continue

            if neighbor in visited:
                continue

            visited.add(neighbor)
            parents[neighbor] = curr

            if neighbor == end:
                path = [end]
                node = end
                while parents[node] is not None:
                    node = parents[node]
                    path.append(node)
                path.reverse()
                return path

            queue.append(neighbor)

    return None

def safe_distance(env, a: int, b: int, adj_list: Dict, nodes: Dict, cache: Dict,
                  path_cache: Optional[Dict[Tuple[int, int], List[int]]] = None) -> Optional[float]:
    """Distance calculation with bidirectional caching."""
    if a == b:
        if path_cache is not None:
            path_cache[(a, b)] = [a]
        return 0.0

    key = (a, b)
    if key in cache:
        if path_cache is not None and key not in path_cache:
            path = find_shortest_path(a, b, adj_list)
            if path:
                path_cache[key] = list(path)
        return cache[key]

    path = find_shortest_path(a, b, adj_list)
    if not path or len(path) < 2:
        cache[key] = None
        return None

    # Use actual road network distances
    dist = 0.0
    for i in range(len(path) - 1):
        edge_dist = env.get_distance(path[i], path[i+1])
        if edge_dist is None:
            cache[key] = None
            return None
        dist += edge_dist

    if path_cache is not None:
        path_cache[(a, b)] = list(path)

    if dist <= 0.0:
        cache[key] = None
        return None

    # Bidirectional caching
    cache[key] = dist
    cache[(b, a)] = dist

    return dist

# ============================================================================
# SOLUTION STRUCTURES
# ============================================================================

class Visit:
    __slots__ = ("node_id", "kind", "ref_id", "sku_delta")

    def __init__(self, node_id, kind, ref_id, sku_delta):
        self.node_id = node_id
        self.kind = kind
        self.ref_id = ref_id
        self.sku_delta = dict(sku_delta)

class Route:
    __slots__ = ("vehicle_id", "home_wh", "visits", "distance", "cost", "load_weight", "load_volume")

    def __init__(self, vehicle_id, home_wh):
        self.vehicle_id = vehicle_id
        self.home_wh = home_wh
        self.visits: List[Visit] = []
        self.distance = 0.0
        self.cost = 0.0
        self.load_weight = 0.0
        self.load_volume = 0.0

class Plan:
    __slots__ = ("routes", "inventory_left", "served_orders", "total_cost",
                 "total_distance", "fully_fulfilled", "fulfillment_ratio", "is_feasible")

    def __init__(self, inventory_left: Dict[str, Dict[str, int]]):
        self.routes: Dict[str, Route] = {}
        self.inventory_left = {wh: dict(inv) for wh, inv in inventory_left.items()}
        self.served_orders: Set[str] = set()
        self.total_cost = 0.0
        self.total_distance = 0.0
        self.fully_fulfilled = 0
        self.fulfillment_ratio = 0.0
        self.is_feasible = True

def clone_route(route: Route) -> Route:
    new_route = Route(route.vehicle_id, route.home_wh)
    new_route.visits = [Visit(v.node_id, v.kind, v.ref_id, v.sku_delta) for v in route.visits]
    new_route.distance = route.distance
    new_route.cost = route.cost
    new_route.load_weight = route.load_weight
    new_route.load_volume = route.load_volume
    return new_route

def clone_plan(plan: Plan) -> Plan:
    cloned = Plan(plan.inventory_left)
    cloned.routes = {vid: clone_route(route) for vid, route in plan.routes.items()}
    cloned.inventory_left = {wh: dict(inv) for wh, inv in plan.inventory_left.items()}
    cloned.served_orders = set(plan.served_orders)
    cloned.total_cost = plan.total_cost
    cloned.total_distance = plan.total_distance
    cloned.fully_fulfilled = plan.fully_fulfilled
    cloned.fulfillment_ratio = plan.fulfillment_ratio
    cloned.is_feasible = plan.is_feasible
    return cloned

# ============================================================================
# UTILITIES
# ============================================================================

def plan_objective(plan):
    return BIG * (1.0 - plan.fulfillment_ratio) + plan.total_cost

def better(a, b):
    if abs(a.fulfillment_ratio - b.fulfillment_ratio) > 1e-9:
        return a.fulfillment_ratio > b.fulfillment_ratio
    if abs(a.total_cost - b.total_cost) > 1e-6:
        return a.total_cost < b.total_cost
    return a.total_distance < b.total_distance

def order_weight_volume(env, order_id):
    req = env.get_order_requirements(order_id)
    total_w, total_v = 0.0, 0.0
    for sku_id, q in req.items():
        sku = env.skus.get(sku_id)
        if sku is None:
            continue
        total_w += sku.weight * q
        total_v += sku.volume * q
    return total_w, total_v

def can_fit_vehicle(env, vehicle_id, add_w, add_v):
    v = env.get_vehicle_by_id(vehicle_id)
    return (add_w <= v.capacity_weight + 1e-9) and (add_v <= v.capacity_volume + 1e-9)

def vehicle_cost_efficiency(env, vehicle_id):
    """Lower score = better (cheaper) vehicle."""
    v = env.get_vehicle_by_id(vehicle_id)
    # Prioritize by fixed cost, then variable cost
    return (v.fixed_cost * 10) + v.cost_per_km

# ============================================================================
# PICKUP PLANNING
# ============================================================================

def plan_pickups_greedy(env, inventory_left, req, start_wh, adj_list, nodes, cache,
                        path_cache, allow_partial=False):
    """Greedy multi-warehouse pickup planning."""
    need = dict(req)
    seq = []
    wh_nodes = {wh: env.get_warehouse_by_id(wh).location.id for wh in inventory_left.keys()}
    current_node = wh_nodes[start_wh]

    for _ in range(1 + 2 * len(inventory_left)):
        if all(q <= 0 for q in need.values()):
            break

        best = None
        for wh, inv in inventory_left.items():
            take = {}
            useful = 0
            for s, q in need.items():
                if q > 0:
                    t = min(q, inv.get(s, 0))
                    if t > 0:
                        take[s] = t
                        useful += t
            if useful == 0:
                continue

            d = safe_distance(env, current_node, wh_nodes[wh], adj_list, nodes, cache, path_cache)
            if d is None:
                continue

            score = d / (1e-6 + useful)
            if best is None or score < best[0]:
                best = (score, wh, take)

        if best is None:
            if allow_partial:
                break
            return None

        _, wh, take = best
        seq.append((wh, take))
        current_node = wh_nodes[wh]
        for s, t in take.items():
            need[s] -= t

    if not allow_partial and any(q > 0 for q in need.values()):
        return None

    return seq

# ============================================================================
# INSERTION OPERATIONS
# ============================================================================

def try_insert_order(env, plan, vehicle_id, home_wh, pickup_seq, order_id,
                     adj_list, nodes, cache, path_cache):
    """Try to insert an order into a route."""
    if vehicle_id not in plan.routes:
        plan.routes[vehicle_id] = Route(vehicle_id, home_wh)

    r = plan.routes[vehicle_id]
    home_node = env.get_warehouse_by_id(home_wh).location.id
    onode = env.get_order_location(order_id)
    req = env.get_order_requirements(order_id)

    visits = []
    for wh, take in pickup_seq:
        wh_node = env.get_warehouse_by_id(wh).location.id
        visits.append(Visit(node_id=wh_node, kind="pickup", ref_id=wh, sku_delta=take))
    visits.append(Visit(node_id=onode, kind="delivery", ref_id=order_id,
                       sku_delta={s: -q for s, q in req.items()}))

    best_pos = None
    best_delta_cost = float("inf")

    for pos in range(len(r.visits) + 1):
        ok, delta_cost = eval_insertion_cost(env, r, home_node, visits, pos, plan,
                                             vehicle_id, adj_list, nodes, cache, path_cache)
        if ok and delta_cost < best_delta_cost:
            best_delta_cost = delta_cost
            best_pos = pos

    if best_pos is None:
        return False

    apply_insertion(env, r, home_wh, visits, best_pos, plan, vehicle_id, adj_list, nodes, cache, path_cache)

    for wh, take in pickup_seq:
        for s, q in take.items():
            plan.inventory_left[wh][s] -= q

    plan.served_orders.add(order_id)
    return True

def eval_insertion_cost(env, route, home_node, new_visits, pos, plan, vehicle_id,
                        adj_list, nodes, cache, path_cache):
    """Evaluate cost delta of inserting visits."""
    seq = [home_node] + [v.node_id for v in route.visits] + [home_node]
    new_nodes = [nv.node_id for nv in new_visits]
    seq2 = seq[:pos+1] + new_nodes + seq[pos+1:]

    dist = 0.0
    for i in range(len(seq2) - 1):
        d = safe_distance(env, seq2[i], seq2[i+1], adj_list, nodes, cache, path_cache)
        if d is None:
            return (False, float("inf"))
        dist += d

    add_w = add_v = 0.0
    for nv in new_visits:
        for s, qty in nv.sku_delta.items():
            sku = env.skus.get(s)
            if not sku:
                continue
            if qty > 0:
                add_w += sku.weight * qty
                add_v += sku.volume * qty

    if not can_fit_vehicle(env, vehicle_id, route.load_weight + add_w, route.load_volume + add_v):
        return (False, float("inf"))

    temp_inventory = {wh: dict(inv) for wh, inv in plan.inventory_left.items()}
    for nv in new_visits:
        if nv.kind == "pickup":
            wh = nv.ref_id
            for s, q in nv.sku_delta.items():
                temp_inventory.setdefault(wh, {})
                temp_inventory[wh][s] = temp_inventory[wh].get(s, 0) - q
                if temp_inventory[wh][s] < -1e-9:
                    return (False, float("inf"))

    old_dist = 0.0
    seq_old = [home_node] + [v.node_id for v in route.visits] + [home_node]
    for i in range(len(seq_old) - 1):
        d = safe_distance(env, seq_old[i], seq_old[i+1], adj_list, nodes, cache, path_cache)
        if d is None:
            return (False, float("inf"))
        old_dist += d

    delta_dist = dist - old_dist
    v = env.get_vehicle_by_id(vehicle_id)
    delta_cost = delta_dist * v.cost_per_km

    if len(route.visits) == 0:
        delta_cost += v.fixed_cost

    return (True, delta_cost)

def apply_insertion(env, route, home_wh, new_visits, pos, plan, vehicle_id,
                    adj_list, nodes, cache, path_cache):
    """Apply insertion and recompute route metrics."""
    route.visits[pos:pos] = new_visits

    home_node = env.get_warehouse_by_id(home_wh).location.id
    seq = [home_node] + [v.node_id for v in route.visits] + [home_node]
    dist = 0.0
    for i in range(len(seq) - 1):
        d = safe_distance(env, seq[i], seq[i+1], adj_list, nodes, cache, path_cache)
        if d is None:
            raise RuntimeError("Invalid edge")
        dist += d

    route.distance = dist
    v = env.get_vehicle_by_id(vehicle_id)
    route.cost = v.fixed_cost + route.distance * v.cost_per_km

    route.load_weight = sum(max(0, env.skus[s].weight * q)
                           for vis in route.visits
                           for s, q in vis.sku_delta.items() if s in env.skus)
    route.load_volume = sum(max(0, env.skus[s].volume * q)
                           for vis in route.visits
                           for s, q in vis.sku_delta.items() if s in env.skus)

def finalize_plan_costs(env, plan, total_orders, adj_list, nodes, cache):
    """Recompute all plan costs and metrics."""
    plan.total_distance = sum(r.distance for r in plan.routes.values())
    plan.total_cost = sum(r.cost for r in plan.routes.values())
    plan.fully_fulfilled = len(plan.served_orders)
    plan.fulfillment_ratio = plan.fully_fulfilled / max(1, total_orders)
    plan.is_feasible = True

# ============================================================================
# ENHANCED INITIAL CONSTRUCTION - AGGRESSIVE PACKING
# ============================================================================

def count_orders_in_route(route):
    """Count unique orders in a route."""
    return len(set(vis.ref_id for vis in route.visits if vis.kind == "delivery"))

def build_initial_with_aggressive_packing(env, adj_list, nodes, cache, path_cache) -> Plan:
    """
    Build initial solution with AGGRESSIVE multi-order packing.

    Strategy:
    1. Sort orders by scarcity
    2. For each order, try HARD to fit into existing routes (up to 7 orders per vehicle)
    3. Only create new vehicle if absolutely necessary
    4. Prefer cheapest vehicles first
    """
    warehouses = list(env.warehouses.keys())
    inventory = {wh: dict(env.get_warehouse_inventory(wh)) for wh in warehouses}
    orders = list(env.get_all_order_ids())
    total_orders = len(orders)

    # Scarcity sort
    sku_total = {}
    for wh, inv in inventory.items():
        for s, q in inv.items():
            sku_total[s] = sku_total.get(s, 0) + q

    def scarcity_score(oid):
        req = env.get_order_requirements(oid)
        s = sum(q / (1e-6 + sku_total.get(k, 0)) for k, q in req.items())
        onode = env.get_order_location(oid)
        min_d = float("inf")
        for wh in warehouses:
            wh_node = env.get_warehouse_by_id(wh).location.id
            d = safe_distance(env, wh_node, onode, adj_list, nodes, cache, path_cache)
            if d is not None:
                min_d = min(min_d, d)
        return (-s, -min_d)

    orders.sort(key=scarcity_score)

    plan = Plan(inventory_left=inventory)

    # Get vehicles sorted by cost efficiency (cheaper first)
    wh_vehicles = {wh: [] for wh in warehouses}
    for vid in env.get_available_vehicles():
        v = env.get_vehicle_by_id(vid)
        wh_vehicles[v.home_warehouse_id].append(vid)

    for wh, vids in wh_vehicles.items():
        vids.sort(key=lambda vid: vehicle_cost_efficiency(env, vid))

    for oid in orders:
        req = env.get_order_requirements(oid)
        ow, ov = order_weight_volume(env, oid)
        inserted = False

        # AGGRESSIVE: Try VERY HARD to fit into existing routes
        # Allow up to 7 orders per vehicle (increased from 3-4)
        existing_routes = []
        for wh in warehouses:
            for vid in wh_vehicles[wh]:
                if vid in plan.routes and len(plan.routes[vid].visits) > 0:
                    route = plan.routes[vid]
                    orders_in_route = count_orders_in_route(route)
                    # Allow more orders per vehicle
                    if orders_in_route < 7:
                        existing_routes.append((vid, wh, orders_in_route))

        # Sort by: fewer orders first (pack existing routes), then by vehicle cost
        existing_routes.sort(key=lambda x: (x[2], vehicle_cost_efficiency(env, x[0])))

        for vid, wh, _ in existing_routes:
            if not can_fit_vehicle(env, vid, ow, ov):
                continue
            pickup_seq = plan_pickups_greedy(env, plan.inventory_left, req, wh, adj_list, nodes, cache, path_cache)
            if pickup_seq is None:
                continue
            if try_insert_order(env, plan, vid, wh, pickup_seq, oid, adj_list, nodes, cache, path_cache):
                inserted = True
                break

        # Only create new vehicle if we exhausted all existing routes
        if not inserted:
            for wh in warehouses:
                for vid in wh_vehicles[wh]:
                    if vid in plan.routes and len(plan.routes[vid].visits) > 0:
                        continue
                    if not can_fit_vehicle(env, vid, ow, ov):
                        continue
                    pickup_seq = plan_pickups_greedy(env, plan.inventory_left, req, wh, adj_list, nodes, cache, path_cache)
                    if pickup_seq is None:
                        continue
                    if try_insert_order(env, plan, vid, wh, pickup_seq, oid, adj_list, nodes, cache, path_cache):
                        inserted = True
                        break
                if inserted:
                    break

    finalize_plan_costs(env, plan, total_orders, adj_list, nodes, cache)
    return plan

# ============================================================================
# 2-OPT IMPROVEMENT
# ============================================================================

def route_sequence_feasible(env, vehicle_id, visits):
    vehicle = env.get_vehicle_by_id(vehicle_id)
    load_by_sku = defaultdict(float)

    for vis in visits:
        for sku_id, delta in vis.sku_delta.items():
            next_qty = load_by_sku[sku_id] + delta
            if next_qty < -1e-9:
                return False
            load_by_sku[sku_id] = next_qty

        total_w = 0.0
        total_v = 0.0
        for sku_id, qty in load_by_sku.items():
            if qty <= 0:
                continue
            sku = env.skus.get(sku_id)
            if sku is None:
                continue
            total_w += sku.weight * qty
            total_v += sku.volume * qty

        if total_w > vehicle.capacity_weight + 1e-6 or total_v > vehicle.capacity_volume + 1e-6:
            return False

    return True

def improve_plan_2opt(env, plan, adj_list, nodes, cache, path_cache, time_limit_sec=180):
    start_time = time.time()

    for vehicle_id, route in list(plan.routes.items()):
        if time.time() - start_time > time_limit_sec:
            break

        if len(route.visits) < 4:
            continue

        improved = True
        while improved and time.time() - start_time < time_limit_sec:
            improved = False

            for i in range(len(route.visits) - 1):
                for j in range(i + 2, len(route.visits)):
                    new_visits = route.visits[:i+1] + route.visits[i+1:j+1][::-1] + route.visits[j+1:]

                    home_node = env.get_warehouse_by_id(route.home_wh).location.id
                    seq = [home_node] + [v.node_id for v in new_visits] + [home_node]

                    new_dist = 0.0
                    valid = True
                    for k in range(len(seq) - 1):
                        d = safe_distance(env, seq[k], seq[k+1], adj_list, nodes, cache, path_cache)
                        if d is None:
                            valid = False
                            break
                        new_dist += d

                    if valid and new_dist < route.distance - 0.01:
                        if not route_sequence_feasible(env, vehicle_id, new_visits):
                            continue
                        route.visits = new_visits
                        route.distance = new_dist
                        v = env.get_vehicle_by_id(vehicle_id)
                        route.cost = v.fixed_cost + route.distance * v.cost_per_km
                        route.load_weight = sum(max(0, env.skus[s].weight * qty)
                                                for vis in route.visits
                                                for s, qty in vis.sku_delta.items()
                                                if qty > 0 and s in env.skus)
                        route.load_volume = sum(max(0, env.skus[s].volume * qty)
                                                for vis in route.visits
                                                for s, qty in vis.sku_delta.items()
                                                if qty > 0 and s in env.skus)
                        improved = True
                        break

                if improved:
                    break

# ============================================================================
# ENHANCED ROUTE CONSOLIDATION - MULTIPLE PASSES
# ============================================================================

def insert_order_existing_routes(env, plan, order_id, adj_list, nodes, cache, path_cache):
    """Try to insert order into active routes, preferring cheaper vehicles."""
    req = env.get_order_requirements(order_id)
    vehicles = sorted(
        [(vid, route) for vid, route in plan.routes.items() if route.visits],
        key=lambda item: vehicle_cost_efficiency(env, item[0])
    )

    for vid, route in vehicles:
        pickup_seq = plan_pickups_greedy(
            env, plan.inventory_left, req, route.home_wh, adj_list, nodes, cache, path_cache
        )
        if pickup_seq is None:
            continue
        if try_insert_order(env, plan, vid, route.home_wh, pickup_seq,
                             order_id, adj_list, nodes, cache, path_cache):
            return True
    return False

def attempt_remove_route(env, plan, vehicle_id, adj_list, nodes, cache,
                         path_cache, total_orders):
    """Attempt to eliminate a vehicle by redistributing its orders."""
    route = plan.routes.get(vehicle_id)
    if route is None or not route.visits:
        return False

    orders = [vis.ref_id for vis in route.visits if vis.kind == "delivery"]
    if not orders:
        return False

    candidate_plan = clone_plan(plan)
    candidate_path_cache = {k: list(v) for k, v in path_cache.items()}
    removed_route = candidate_plan.routes.pop(vehicle_id, None)
    if removed_route is None:
        return False

    # Return inventory
    for vis in removed_route.visits:
        if vis.kind == "pickup":
            wh = vis.ref_id
            wh_inv = candidate_plan.inventory_left.setdefault(wh, {})
            for sku, qty in vis.sku_delta.items():
                wh_inv[sku] = wh_inv.get(sku, 0) + qty

    for oid in orders:
        candidate_plan.served_orders.discard(oid)

    # Try to reinsert all orders
    def order_key(oid):
        w, v = order_weight_volume(env, oid)
        return -(w + v)

    for oid in sorted(orders, key=order_key):
        if not insert_order_existing_routes(env, candidate_plan, oid, adj_list, nodes, cache, candidate_path_cache):
            return False

    finalize_plan_costs(env, candidate_plan, total_orders, adj_list, nodes, cache)

    # Apply changes
    plan.routes = candidate_plan.routes
    plan.inventory_left = candidate_plan.inventory_left
    plan.served_orders = candidate_plan.served_orders
    plan.total_cost = candidate_plan.total_cost
    plan.total_distance = candidate_plan.total_distance
    plan.fully_fulfilled = candidate_plan.fully_fulfilled
    plan.fulfillment_ratio = candidate_plan.fulfillment_ratio
    plan.is_feasible = candidate_plan.is_feasible

    path_cache.clear()
    path_cache.update(candidate_path_cache)
    return True

def reduce_route_fixed_cost_aggressive(env, plan, adj_list, nodes, cache, path_cache, total_orders, max_iterations=30):
    """
    AGGRESSIVE route consolidation - multiple passes.

    Try to eliminate expensive vehicles by redistributing orders.
    Runs multiple iterations until no more consolidation possible.
    """
    improved = True
    iterations = 0

    while improved and iterations < max_iterations:
        improved = False
        iterations += 1

        # Sort by vehicle cost efficiency (most expensive first)
        candidates = sorted(
            [vid for vid, route in plan.routes.items() if route.visits],
            key=lambda vid: vehicle_cost_efficiency(env, vid),
            reverse=True
        )

        for vid in candidates:
            if attempt_remove_route(env, plan, vid, adj_list, nodes, cache, path_cache, total_orders):
                improved = True
                print(f"  Eliminated vehicle {vid} (iteration {iterations})")
                break

# ============================================================================
# SOLUTION CONVERSION
# ============================================================================

def convert_to_solution(env, plan, adj_list, path_cache):
    """Convert Plan to solution format."""
    solution = {'routes': []}

    for vid, route in plan.routes.items():
        if len(route.visits) == 0:
            continue

        wh = env.get_warehouse_by_id(route.home_wh)
        home_node = wh.location.id

        steps = []
        current_node = home_node

        i = 0
        while i < len(route.visits):
            vis = route.visits[i]
            destination = vis.node_id

            path = None
            if path_cache is not None:
                cached_path = path_cache.get((current_node, destination))
                if cached_path:
                    path = list(cached_path)
            if not path:
                path = find_shortest_path(current_node, destination, adj_list)
                if path_cache is not None and path:
                    path_cache[(current_node, destination)] = list(path)
            if not path:
                i += 1
                continue

            for node in path[1:-1]:
                steps.append({'node_id': node, 'pickups': [], 'deliveries': [], 'unloads': []})

            pickups_at_node = []
            deliveries_at_node = []

            while i < len(route.visits) and route.visits[i].node_id == destination:
                curr_vis = route.visits[i]
                if curr_vis.kind == "pickup":
                    for sku, qty in curr_vis.sku_delta.items():
                        pickups_at_node.append({'warehouse_id': curr_vis.ref_id, 'sku_id': sku, 'quantity': qty})
                else:
                    for sku, qty in curr_vis.sku_delta.items():
                        deliveries_at_node.append({'order_id': curr_vis.ref_id, 'sku_id': sku, 'quantity': -qty})
                i += 1

            steps.append({
                'node_id': destination,
                'pickups': pickups_at_node,
                'deliveries': deliveries_at_node,
                'unloads': []
            })

            current_node = destination

        if not steps or steps[0]['node_id'] != home_node:
            steps.insert(0, {'node_id': home_node, 'pickups': [], 'deliveries': [], 'unloads': []})

        path_back = find_shortest_path(current_node, home_node, adj_list)
        if path_cache is not None and not path_back:
            cached_back = path_cache.get((current_node, home_node))
            if cached_back:
                path_back = list(cached_back)
        if not path_back:
            continue

        for node in path_back[1:]:
            steps.append({'node_id': node, 'pickups': [], 'deliveries': [], 'unloads': []})

        if not steps or steps[-1]['node_id'] != home_node:
            steps.append({'node_id': home_node, 'pickups': [], 'deliveries': [], 'unloads': []})

        solution['routes'].append({'vehicle_id': vid, 'steps': steps})

    return solution

# ============================================================================
# MAIN SOLVER
# ============================================================================

def solver(env: LogisticsEnvironment):
    """Main solver with aggressive fixed cost minimization."""
    random.seed(42)
    start = time.time()

    print("=" * 70)
    print("VIBECODERS FIXED COST MINIMIZATION SOLVER v414")
    print("=" * 70)

    road_network = env.get_road_network_data()
    adj_list = road_network.get('adjacency_list', {})
    nodes = env.nodes
    cache = {}
    path_cache: Dict[Tuple[int, int], List[int]] = {}
    total_orders = len(env.get_all_order_ids())

    # Build initial solution with aggressive packing
    print("Building solution with aggressive multi-order packing...")
    seed = build_initial_with_aggressive_packing(env, adj_list, nodes, cache, path_cache)
    vehicles_used = len([r for r in seed.routes.values() if r.visits])
    print(f"Initial: {seed.fulfillment_ratio:.1%} fulfillment, cost=${seed.total_cost:.2f}, vehicles={vehicles_used}")

    # AGGRESSIVE route consolidation (multiple passes)
    elapsed = time.time() - start
    time_remaining = TIME_LIMIT - elapsed

    if time_remaining > 180:
        print("\nAggressive route consolidation (multiple passes)...")
        reduce_route_fixed_cost_aggressive(env, seed, adj_list, nodes, cache, path_cache, total_orders, max_iterations=30)
        finalize_plan_costs(env, seed, total_orders, adj_list, nodes, cache)
        vehicles_used = len([r for r in seed.routes.values() if r.visits])
        print(f"After consolidation: cost=${seed.total_cost:.2f}, vehicles={vehicles_used}")

    # 2-opt improvement
    elapsed = time.time() - start
    time_remaining = TIME_LIMIT - elapsed

    if time_remaining > 120 and seed.fulfillment_ratio == 1.0:
        print("\nApplying 2-opt improvements...")
        improve_plan_2opt(env, seed, adj_list, nodes, cache, path_cache, time_limit_sec=min(300, time_remaining - 90))
        finalize_plan_costs(env, seed, total_orders, adj_list, nodes, cache)
        print(f"After 2-opt: cost=${seed.total_cost:.2f}, distance={seed.total_distance:.2f}km")

    # FINAL consolidation pass after 2-opt
    elapsed = time.time() - start
    time_remaining = TIME_LIMIT - elapsed

    if time_remaining > 60:
        print("\nFinal consolidation pass...")
        reduce_route_fixed_cost_aggressive(env, seed, adj_list, nodes, cache, path_cache, total_orders, max_iterations=10)
        finalize_plan_costs(env, seed, total_orders, adj_list, nodes, cache)
        vehicles_used = len([r for r in seed.routes.values() if r.visits])
        print(f"After final consolidation: cost=${seed.total_cost:.2f}, vehicles={vehicles_used}")

    # Convert to solution format
    solution = convert_to_solution(env, seed, adj_list, path_cache)

    elapsed = time.time() - start
    vehicles_used = len([r for r in seed.routes.values() if r.visits])
    fixed_cost = sum(env.get_vehicle_by_id(vid).fixed_cost for vid, r in seed.routes.items() if r.visits)
    variable_cost = seed.total_cost - fixed_cost

    print(f"\n{'=' * 70}")
    print(f"COMPLETE in {elapsed:.1f}s")
    print(f"Fulfillment: {seed.fulfillment_ratio:.1%}")
    print(f"Vehicles used: {vehicles_used}/{len(env.get_available_vehicles())}")
    print(f"Fixed cost: ${fixed_cost:.2f}")
    print(f"Variable cost: ${variable_cost:.2f}")
    print(f"TOTAL COST: ${seed.total_cost:.2f}")
    print(f"Total distance: {seed.total_distance:.2f}km")
    print("=" * 70)

    return solution

my_solver = solver

if __name__ == '__main__':
    env = LogisticsEnvironment()
    result = solver(env)

    print("\nValidating solution...")
    is_valid, msg, summary = env.validate_solution_complete(result)
    print(f"Validation: {is_valid} - {msg}")

    if is_valid:
        stats = env.get_solution_statistics(result, summary)
        print(f"Orders served: {stats.get('unique_orders_served', 0)}/{stats.get('total_orders', 0)}")
        print(f"Total cost: ${stats.get('total_cost', 0):,.2f}")
        print(f"Total distance: {stats.get('total_distance', 0):.2f} km")
        print(f"Vehicles used: {stats.get('unique_vehicles_used', 0)}/{stats.get('total_vehicles', 0)}")
