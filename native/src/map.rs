use bevy::prelude::*;
use serde::Deserialize;
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Ordering;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct MapBounds {
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub min_z: f32,
    pub max_z: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpawnPointDef {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    #[serde(default)]
    pub yaw: f32,
    #[serde(default)]
    pub floor: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WalkableSurface {
    pub id: String,
    pub kind: String, // "flat" | "ramp"
    pub min_x: f32,
    pub max_x: f32,
    pub min_z: f32,
    pub max_z: f32,
    pub y_min_z: f32,
    pub y_max_z: f32,
    pub floor: i32,
}

impl WalkableSurface {
    #[inline]
    pub fn contains_xz(&self, x: f32, z: f32, pad: f32) -> bool {
        x >= self.min_x - pad
            && x <= self.max_x + pad
            && z >= self.min_z - pad
            && z <= self.max_z + pad
    }

    #[inline]
    pub fn height_at(&self, z: f32) -> f32 {
        if self.kind == "flat" || (self.max_z - self.min_z).abs() < 1e-4 {
            return self.y_min_z;
        }
        let t = ((z - self.min_z) / (self.max_z - self.min_z)).clamp(0.0, 1.0);
        self.y_min_z + (self.y_max_z - self.y_min_z) * t
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ColliderBox {
    pub id: String,
    pub tag: String,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub min_z: f32,
    pub max_z: f32,
    #[serde(default = "default_true")]
    pub blocks_bullets: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct DoorDef {
    pub id: String,
    pub name: String,
    pub cost: i32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
    pub h: f32,
    pub d: f32,
    pub floor: i32,
}

impl DoorDef {
    pub fn to_collider(&self) -> ColliderBox {
        ColliderBox {
            id: self.id.clone(),
            tag: "door".into(),
            min_x: self.x - self.w * 0.5,
            max_x: self.x + self.w * 0.5,
            min_y: self.y,
            max_y: self.y + self.h,
            min_z: self.z - self.d * 0.5,
            max_z: self.z + self.d * 0.5,
            blocks_bullets: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LightDef {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub shadows: bool,
    pub kind: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PropDef {
    pub model: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub ry: f32,
    pub scale: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RelayDef {
    pub id: String,
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub floor: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WallBuyDef {
    pub weapon_id: String,
    pub cost: i32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub floor: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PerkStationDef {
    pub perk_id: String,
    pub name: String,
    pub cost: i32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub floor: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NavNodeDef {
    pub id: usize,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub floor: i32,
    pub zone: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FacilityMapData {
    pub id: String,
    pub name: String,
    pub glb: String,
    pub bounds: MapBounds,
    pub squad_spawns: Vec<SpawnPointDef>,
    pub power_switch: SpawnPointDef,
    pub pack_a_punch: SpawnPointDef,
    pub relays: Vec<RelayDef>,
    pub warden_spawn: SpawnPointDef,
    pub wall_buys: Vec<WallBuyDef>,
    pub perks: Vec<PerkStationDef>,
    pub zombie_spawns: Vec<SpawnPointDef>,
    pub walkable_surfaces: Vec<WalkableSurface>,
    pub colliders: Vec<ColliderBox>,
    pub doors: Vec<DoorDef>,
    pub lights: Vec<LightDef>,
    pub props: Vec<PropDef>,
    pub nav_nodes: Vec<NavNodeDef>,
    pub nav_edges: Vec<[usize; 2]>,
}

/// Runtime 3D Multi-Floor Map Resource (exact physics, LoS, Lidar & 3D navmesh routing).
#[derive(Resource)]
pub struct FacilityMap {
    pub data: FacilityMapData,
    pub adj: Vec<Vec<(usize, f32)>>,
    pub door_open: Vec<bool>,
    pub door_colliders: Vec<ColliderBox>,
}

impl FacilityMap {
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Failed reading map {}: {}", path.as_ref().display(), e))?;
        let data: FacilityMapData =
            serde_json::from_str(&raw).map_err(|e| format!("Invalid map JSON: {}", e))?;
        let n = data.nav_nodes.len();
        let mut adj = vec![Vec::new(); n];
        for &[a, b] in &data.nav_edges {
            if a < n && b < n {
                let na = &data.nav_nodes[a];
                let nb = &data.nav_nodes[b];
                let dist = Vec3::new(na.x - nb.x, (na.y - nb.y) * 1.15, na.z - nb.z).length();
                adj[a].push((b, dist));
                adj[b].push((a, dist));
            }
        }
        let door_colliders = data.doors.iter().map(|d| d.to_collider()).collect();
        let door_open = vec![false; data.doors.len()];
        Ok(Self {
            data,
            adj,
            door_open,
            door_colliders,
        })
    }

    /// Finds the highest walkable floor/ramp surface supporting an entity at `(x, cur_y, z)`.
    /// Allows true 3D multi-floor overhangs (walking under catwalks at Y=0 while teammates sprint at Y=+4.2!).
    pub fn resolve_support_y(&self, x: f32, cur_y: f32, z: f32, step_up: f32) -> f32 {
        let mut best_y = self.data.bounds.min_y - 2.0;
        for s in &self.data.walkable_surfaces {
            if !s.contains_xz(x, z, 0.22) {
                continue;
            }
            let sy = s.height_at(z);
            if sy <= cur_y + step_up && sy > best_y {
                best_y = sy;
            }
        }
        if best_y < self.data.bounds.min_y {
            -4.2
        } else {
            best_y
        }
    }

    /// Checks whether a probe point `(x, cur_y, z)` has solid floor nearby or is a drop-off ledge.
    pub fn probe_floor_delta(&self, x: f32, cur_y: f32, z: f32) -> f32 {
        let sy = self.resolve_support_y(x, cur_y, z, 0.75);
        ((sy - cur_y) / 4.2).clamp(-1.0, 1.0)
    }

    /// Resolves XZ circle collision against all static & closed-door 3D AABB colliders overlapping `[y + 0.15, y + height]`.
    pub fn resolve_horizontal(&self, pos: Vec3, radius: f32, height: f32) -> Vec3 {
        let mut px = pos.x.clamp(self.data.bounds.min_x + radius, self.data.bounds.max_x - radius);
        let mut pz = pos.z.clamp(self.data.bounds.min_z + radius, self.data.bounds.max_z - radius);
        let y_min = pos.y + 0.18;
        let y_max = pos.y + height;

        let push_box = |px: &mut f32, pz: &mut f32, c: &ColliderBox| {
            if c.max_y <= y_min || c.min_y >= y_max {
                return;
            }
            let cx = px.clamp(c.min_x, c.max_x);
            let cz = pz.clamp(c.min_z, c.max_z);
            let dx = *px - cx;
            let dz = *pz - cz;
            let d2 = dx * dx + dz * dz;
            if d2 < radius * radius {
                if d2 > 1e-8 {
                    let d = d2.sqrt();
                    let push = radius - d;
                    *px += (dx / d) * push;
                    *pz += (dz / d) * push;
                } else {
                    let dl = (*px - c.min_x).abs();
                    let dr = (c.max_x - *px).abs();
                    let df = (*pz - c.min_z).abs();
                    let db = (c.max_z - *pz).abs();
                    let m = dl.min(dr).min(df).min(db);
                    if (m - dl).abs() < 1e-5 {
                        *px = c.min_x - radius;
                    } else if (m - dr).abs() < 1e-5 {
                        *px = c.max_x + radius;
                    } else if (m - df).abs() < 1e-5 {
                        *pz = c.min_z - radius;
                    } else {
                        *pz = c.max_z + radius;
                    }
                }
            }
        };

        for _ in 0..2 {
            for c in &self.data.colliders {
                push_box(&mut px, &mut pz, c);
            }
            for (i, dc) in self.door_colliders.iter().enumerate() {
                if !self.door_open[i] {
                    push_box(&mut px, &mut pz, dc);
                }
            }
        }
        Vec3::new(px, pos.y, pz)
    }

    /// 3D raycast against all bullet-blocking (or walk-blocking) AABBs. Returns hit distance in `[0, max_dist]`.
    pub fn raycast_world(&self, origin: Vec3, dir: Vec3, max_dist: f32, bullets_only: bool) -> f32 {
        let mut best = max_dist;
        let inv_x = if dir.x.abs() > 1e-6 { 1.0 / dir.x } else { f32::INFINITY };
        let inv_y = if dir.y.abs() > 1e-6 { 1.0 / dir.y } else { f32::INFINITY };
        let inv_z = if dir.z.abs() > 1e-6 { 1.0 / dir.z } else { f32::INFINITY };

        let test_aabb = |c: &ColliderBox, best: &mut f32| {
            if bullets_only && !c.blocks_bullets {
                return;
            }
            let (mut tmin, mut tmax) = (0.0_f32, *best);
            if inv_x.is_finite() {
                let mut t1 = (c.min_x - origin.x) * inv_x;
                let mut t2 = (c.max_x - origin.x) * inv_x;
                if t1 > t2 { std::mem::swap(&mut t1, &mut t2); }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax { return; }
            } else if origin.x < c.min_x || origin.x > c.max_x {
                return;
            }
            if inv_y.is_finite() {
                let mut t1 = (c.min_y - origin.y) * inv_y;
                let mut t2 = (c.max_y - origin.y) * inv_y;
                if t1 > t2 { std::mem::swap(&mut t1, &mut t2); }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax { return; }
            } else if origin.y < c.min_y || origin.y > c.max_y {
                return;
            }
            if inv_z.is_finite() {
                let mut t1 = (c.min_z - origin.z) * inv_z;
                let mut t2 = (c.max_z - origin.z) * inv_z;
                if t1 > t2 { std::mem::swap(&mut t1, &mut t2); }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax { return; }
            } else if origin.z < c.min_z || origin.z > c.max_z {
                return;
            }
            if tmin >= 0.0 && tmin < *best {
                *best = tmin;
            }
        };

        for c in &self.data.colliders {
            test_aabb(c, &mut best);
        }
        for (i, dc) in self.door_colliders.iter().enumerate() {
            if !self.door_open[i] {
                test_aabb(dc, &mut best);
            }
        }
        best
    }

    #[inline]
    pub fn has_los(&self, a: Vec3, b: Vec3) -> bool {
        let d = b - a;
        let dist = d.length();
        if dist < 0.08 {
            return true;
        }
        let hit = self.raycast_world(a, d / dist, dist, true);
        hit >= dist - 0.15
    }

    /// Checks whether an entity can walk in a straight line from `from` to `to` without hitting
    /// walls, closed blast doors, pillars, railings (`bullets_only = false`), or crossing floor pits.
    /// Keeps `has_los` (`bullets_only = true`) intact for shooting and AI combat sightlines!
    pub fn is_walkable_direct(&self, from: Vec3, to: Vec3) -> bool {
        if (from.y - to.y).abs() >= 0.85 {
            return false;
        }
        let delta = to - from;
        let horiz = Vec3::new(delta.x, 0.0, delta.z);
        let h_dist = horiz.length();
        if h_dist < 0.08 {
            return true;
        }
        let dist = delta.length();
        let dir = delta / dist;
        let right = Vec3::new(-horiz.z / h_dist, 0.0, horiz.x / h_dist) * 0.30;

        // 3 parallel torso-height rays (center + ±0.30m shoulders) against ALL walk-blocking
        // colliders (including railings, stair guardrails, pillars, walls, and closed doors).
        for offset in [Vec3::ZERO, right, -right] {
            let origin = from + offset + Vec3::Y * 0.90;
            let hit = self.raycast_world(origin, dir, dist, false);
            if hit < dist - 0.12 {
                return false;
            }
        }

        // 4 intermediate floor-support checks guarantee zero shortcuts across the 4.2m Atrium pit
        // or 8.4m Upper Catwalk drop shafts!
        for t in [0.2_f32, 0.4, 0.6, 0.8] {
            let sample = from.lerp(to, t);
            let sy = self.resolve_support_y(sample.x, sample.y + 0.15, sample.z, 0.72);
            if (sy - sample.y).abs() > 0.65 {
                return false;
            }
        }
        true
    }

    /// Finds the nearest nav node on the same unobstructed side of walls and closed blast doors.
    /// Prevents snapping through closed blast doors or partition walls into adjacent zones!
    pub fn nearest_nav_node(&self, pos: Vec3) -> usize {
        let mut best_walk: Option<(f32, usize)> = None;
        let mut best_los: Option<(f32, usize)> = None;
        let mut best_any: (f32, usize) = (f32::MAX, 0);

        for (i, n) in self.data.nav_nodes.iter().enumerate() {
            let dy_raw = (n.y - pos.y).abs();
            // Penalize vertical mismatch so entities snap to their own floor!
            let dy = (n.y - pos.y) * 2.4;
            let d2 = (n.x - pos.x).powi(2) + dy * dy + (n.z - pos.z).powi(2);
            if d2 < best_any.0 {
                best_any = (d2, i);
            }

            let npos = Vec3::new(n.x, n.y, n.z);
            if dy_raw < 1.2 && self.is_walkable_direct(pos, npos) {
                if best_walk.map_or(true, |(bd, _)| d2 < bd) {
                    best_walk = Some((d2, i));
                }
            } else if dy_raw < 2.2
                && self.has_los(pos + Vec3::Y * 1.0, npos + Vec3::Y * 1.0)
                && best_los.map_or(true, |(bd, _)| d2 < bd)
            {
                best_los = Some((d2, i));
            }
        }

        best_walk
            .or(best_los)
            .map(|(_, i)| i)
            .unwrap_or(best_any.1)
    }

    /// Core 3D Multi-Floor A* solver returning `(next_waypoint, total_path_dist)` ONLY when an open
    /// door-passable path exists between `from` and `to`. Returns `None` if separated by closed doors.
    fn run_astar_3d(&self, from: Vec3, to: Vec3) -> Option<(Vec3, f32)> {
        if self.is_walkable_direct(from, to) {
            return Some((to, from.distance(to)));
        }
        let start = self.nearest_nav_node(from);
        let goal = self.nearest_nav_node(to);
        if start == goal {
            // Confirm `from` and `to` aren't separated by a solid wall/closed door sharing a fallback node
            if (from.y - to.y).abs() < 2.0
                && !self.has_los(from + Vec3::Y * 1.0, to + Vec3::Y * 1.0)
            {
                return None;
            }
            return Some((to, from.distance(to)));
        }

        let n = self.data.nav_nodes.len();
        let mut g_score = vec![f32::INFINITY; n];
        let mut came_from: HashMap<usize, usize> = HashMap::new();
        let mut heap = BinaryHeap::new();

        g_score[start] = 0.0;
        heap.push(AStarState { cost: 0.0, node: start });

        let goal_pos = Vec3::new(
            self.data.nav_nodes[goal].x,
            self.data.nav_nodes[goal].y,
            self.data.nav_nodes[goal].z,
        );

        while let Some(AStarState { node, .. }) = heap.pop() {
            if node == goal {
                break;
            }
            for &(next, w) in &self.adj[node] {
                // Skip closed-door edges between courtyard/atrium and armory/biolab
                if !self.is_edge_passable(node, next) {
                    continue;
                }
                let cand = g_score[node] + w;
                if cand < g_score[next] {
                    g_score[next] = cand;
                    came_from.insert(next, node);
                    let np = &self.data.nav_nodes[next];
                    let h = Vec3::new(np.x, np.y, np.z).distance(goal_pos);
                    heap.push(AStarState { cost: cand + h, node: next });
                }
            }
        }

        if !came_from.contains_key(&goal) {
            return None;
        }
        let mut cur = goal;
        while let Some(&prev) = came_from.get(&cur) {
            if prev == start {
                break;
            }
            cur = prev;
        }
        // Check whether `from` is already advancing along the XZ edge `start_pos -> wp_pos`.
        // Crucial on staircases & ramps where `|from.y - wp_pos.y| >= 0.85` makes flat
        // `is_walkable_direct` return false — never pull a climbing/descending entity backwards!
        let start_node = &self.data.nav_nodes[start];
        let start_pos = Vec3::new(start_node.x, start_node.y, start_node.z);
        let wp_node = &self.data.nav_nodes[cur];
        let wp_pos = Vec3::new(wp_node.x, wp_node.y, wp_node.z);
        let edge_xz = Vec2::new(wp_pos.x - start_pos.x, wp_pos.z - start_pos.z);
        let edge_len_sq = edge_xz.length_squared();
        let on_edge_segment = if edge_len_sq > 1e-4 {
            let rel_xz = Vec2::new(from.x - start_pos.x, from.z - start_pos.z);
            let t = rel_xz.dot(edge_xz) / edge_len_sq;
            let closest = edge_xz * t.clamp(0.0, 1.0);
            let perp_dist = (rel_xz - closest).length();
            t > 0.0 && t <= 1.0 && perp_dist < 1.35
        } else {
            false
        };
        let (next_wp, total_dist) = if on_edge_segment {
            let rem = (g_score[goal] - start_pos.distance(wp_pos)).max(0.0) + from.distance(wp_pos);
            (wp_pos, rem)
        } else if from.distance(start_pos) > 1.8 && !self.is_walkable_direct(from, wp_pos) {
            (start_pos, g_score[goal] + from.distance(start_pos))
        } else {
            (wp_pos, g_score[goal] + from.distance(start_pos))
        };
        Some((next_wp, total_dist))
    }

    /// Returns `Some(path_dist)` if an unlocked 3D walkable path exists from `from` to `to`,
    /// or `None` if separated by closed blast doors.
    #[allow(dead_code)]
    pub fn path_distance_3d(&self, from: Vec3, to: Vec3) -> Option<f32> {
        self.run_astar_3d(from, to).map(|(_, d)| d)
    }

    /// Returns `true` iff `to` is reachable from `from` through currently unlocked doors.
    #[allow(dead_code)]
    #[inline]
    pub fn is_reachable_3d(&self, from: Vec3, to: Vec3) -> bool {
        self.path_distance_3d(from, to).is_some()
    }

    /// 3D Multi-Floor A* pathfinding: returns the next world waypoint from `from` toward `to`.
    pub fn next_waypoint_3d(&self, from: Vec3, to: Vec3) -> (Vec3, f32) {
        self.run_astar_3d(from, to)
            .unwrap_or_else(|| (to, from.distance(to)))
    }

    fn is_edge_passable(&self, a: usize, b: usize) -> bool {
        let za = self.data.nav_nodes[a].zone.as_str();
        let zb = self.data.nav_nodes[b].zone.as_str();
        if za == zb {
            return true;
        }
        let touches = |x: &str, y: &str| (za == x && zb == y) || (za == y && zb == x);
        if touches("courtyard", "armory") {
            return *self.door_open.get(0).unwrap_or(&true);
        }
        if touches("courtyard", "biolab") {
            return *self.door_open.get(1).unwrap_or(&true);
        }
        if touches("atrium", "armory") {
            return *self.door_open.get(2).unwrap_or(&true);
        }
        if touches("atrium", "biolab") {
            return *self.door_open.get(3).unwrap_or(&true);
        }
        true
    }
}

#[derive(Copy, Clone)]
struct AStarState {
    cost: f32,
    node: usize,
}

impl Eq for AStarState {}
impl PartialEq for AStarState {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node && self.cost.to_bits() == other.cost.to_bits()
    }
}
impl Ord for AStarState {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for AStarState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_3_floor_overhangs_and_3d_navmesh() {
        let map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");
        // Ground Atrium gallery directly UNDER Upper Catwalk at X=-12, Z=-4
        let y_gnd = map.resolve_support_y(-12.0, 0.0, -4.0, 0.72);
        assert!((y_gnd - 0.0).abs() < 0.05, "Expected ground floor 0.0 under overhang, got {}", y_gnd);
        // Upper Catwalk at X=-12, Z=-4
        let y_up = map.resolve_support_y(-12.0, 4.2, -4.0, 0.72);
        assert!((y_up - 4.2).abs() < 0.05, "Expected upper catwalk +4.2, got {}", y_up);
        // Mid-staircase ramp slope at X=-12, Z=+7 (halfway between Z=+12 Y=0 and Z=+2 Y=4.2 -> Y=2.1!)
        let y_mid = map.resolve_support_y(-12.0, 2.0, 7.0, 0.72);
        assert!((y_mid - 2.1).abs() < 0.1, "Expected mid-stair height ~2.1, got {}", y_mid);
        // Sub-Level Reactor Vault at X=0, Z=3, Y=-4.2
        let y_sub = map.resolve_support_y(0.0, -4.2, 3.0, 0.72);
        assert!((y_sub - (-4.2)).abs() < 0.05, "Expected reactor vault -4.2, got {}", y_sub);
        // 3D A* routing from Courtyard (Y=0) to Upper Overlook Pack-a-Punch (Y=+4.2)
        let (wp, dist) = map.next_waypoint_3d(Vec3::new(0.0, 0.0, 20.0), Vec3::new(0.0, 4.2, -14.5));
        assert!(dist > 15.0 && dist < 80.0 && wp.is_finite());
    }

    #[test]
    fn verifies_walkable_direct_rejects_railings_and_atrium_pit() {
        let map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");
        // Ramp/Generator edge across the 4.2m Atrium pit toward Courtyard MUST NOT shortcut!
        let ramp_pos = Vec3::new(8.2, -1.0, -13.5);
        let courtyard_pos = Vec3::new(0.0, 0.0, 19.5);
        assert!(
            !map.is_walkable_direct(ramp_pos, courtyard_pos),
            "Walkable direct shortcut must reject railings and open Atrium pit!"
        );
        let (wp, _) = map.next_waypoint_3d(ramp_pos, courtyard_pos);
        assert!(
            wp.distance(courtyard_pos) > 5.0,
            "next_waypoint_3d must route via 3D navmesh instead of cutting across pit (got {:?})",
            wp
        );
    }

    #[test]
    fn verifies_closed_biolab_door_never_snaps_across_wall_and_routes_around() {
        let mut map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");
        // Open ONLY south Bio-Lab door (door[1]); keep north Bio-Lab Atrium gate (door[3]) CLOSED!
        map.door_open[1] = true;
        map.door_open[3] = false;

        let inside_biolab_near_closed_gate = Vec3::new(14.6, 0.0, -4.8);
        let nearest = map.nearest_nav_node(inside_biolab_near_closed_gate);
        assert_eq!(
            map.data.nav_nodes[nearest].zone, "biolab",
            "nearest_nav_node must stay inside biolab instead of snapping through closed door[3] into {}",
            map.data.nav_nodes[nearest].zone
        );

        let power_switch = Vec3::new(
            map.data.power_switch.x,
            map.data.power_switch.y,
            map.data.power_switch.z,
        );
        let (wp, dist) = map.next_waypoint_3d(inside_biolab_near_closed_gate, power_switch);
        assert!(
            wp.x >= 14.5,
            "Next waypoint from Bio-Lab toward Power must route back through open Bio-Lab corridor (x >= 14.5), NOT west through closed door[3] (got {:?})",
            wp
        );
        assert!(dist > 20.0 && dist.is_finite());
    }

    #[test]
    fn verifies_locked_rooms_are_unreachable_until_door_opens() {
        let mut map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");
        let courtyard = Vec3::new(0.0, 0.0, 19.5);
        let armory_pos = Vec3::new(-18.5, 0.0, 0.0);
        let biolab_pos = Vec3::new(18.5, 0.0, 9.5);

        assert!(!map.is_reachable_3d(armory_pos, courtyard), "Locked Armory must be unreachable");
        assert!(!map.is_reachable_3d(biolab_pos, courtyard), "Locked Bio-Lab must be unreachable");

        map.door_open[0] = true;
        map.door_open[1] = true;
        assert!(map.is_reachable_3d(armory_pos, courtyard), "Unlocked Armory must be reachable");
        assert!(map.is_reachable_3d(biolab_pos, courtyard), "Unlocked Bio-Lab must be reachable");
    }

    #[test]
    fn verifies_stair_and_ramp_climb_never_oscillates() {
        let map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");
        // Entity advancing up west staircase past mouth (z=11.6, >1.8m past node 4 at z=13.5) toward Overlook (+4.2m)
        let climbing_pos = Vec3::new(-12.0, 0.17, 11.6);
        let overlook = Vec3::new(0.0, 4.2, -14.5);
        let (wp, _) = map.next_waypoint_3d(climbing_pos, overlook);
        assert!(
            wp.z < climbing_pos.z - 1.0 && wp.y > climbing_pos.y + 0.5,
            "Stair climb must advance UP the staircase toward mid-stair node instead of oscillating back to mouth (got {:?})",
            wp
        );
    }
}
