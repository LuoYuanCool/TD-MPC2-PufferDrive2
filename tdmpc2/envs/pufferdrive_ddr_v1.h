/* Read-only reward geometry for the Classic SDC adapter. drive.h is included by the caller. */
#ifndef PUFFERDRIVE_DDR_V1_H
#define PUFFERDRIVE_DDR_V1_H

#define DDR_PARAMS(X) \
    X(drive_weight) X(risk_weight) X(speed_weight) X(comfort_weight) X(goal_weight) \
    X(collision_weight) X(offroad_weight) X(progress_scale_m) X(road_floor) X(lateral_scale_m) \
    X(speed_factor_floor) X(ttc_horizon_s) X(free_speed_mps) X(comfort_lateral_accel_mps2) \
    X(headway_s) X(standstill_gap_m) X(speed_tolerance_mps) X(speed_tolerance_ratio) \
    X(overspeed_scale_mps) X(jerk_scale_mps3) X(steering_change_scale_rad) X(jerk_share) \
    X(goal_ramp_m) X(lane_match_radius_m) X(lane_direction_penalty_m) X(lane_switch_penalty_m) \
    X(curve_preview_m) X(lead_lateral_margin_m) X(lead_min_heading_cos)
#define DDR_MEMBER(k) float k;
typedef struct { DDR_PARAMS(DDR_MEMBER) } DDRParams;
#undef DDR_MEMBER

/* Order is shared by step buffers and the persisted binary training log. */
#define DDR_COLUMNS(X) \
    X(progress) X(road) X(safety) X(speed_score) X(risk_cost) X(overspeed_cost) X(comfort_cost) \
    X(drive_reward) X(risk_reward) X(speed_reward) X(comfort_reward) X(goal_reward) \
    X(collision_reward) X(offroad_reward) X(training_reward) X(native_reward) X(speed_mps) \
    X(reference_speed_mps) X(curve_speed_mps) X(lead_speed_limit_mps) X(ttc_capped_s) \
    X(lane_found) X(threat) X(longitudinal_jerk) X(steering_change)
#define DDR_ENUM(k) DDR_##k,
enum { DDR_COLUMNS(DDR_ENUM) DDR_COUNT };
#undef DDR_ENUM

typedef struct {
    int previous_lane;
    bool has_control_history, unsafe;
    float acceleration, steering;
} DDRHistory;

typedef struct {
    int lane, segment;
    float distance, alignment, ux, uy, along_segment, length;
} DDRLane;

static int ddr_read_params(PyObject *mapping, DDRParams *params) {
#define DDR_LOAD(k) do { \
    PyObject *v = PyDict_GetItemString(mapping, #k); \
    if (!v) { PyErr_Format(PyExc_KeyError, "Missing DDR-v1 parameter %s", #k); return -1; } \
    double d = PyFloat_AsDouble(v); \
    if (PyErr_Occurred()) return -1; \
    if (!isfinite(d) || d < 0.0 || d > FLT_MAX) { PyErr_Format(PyExc_ValueError, "Invalid DDR-v1 parameter %s", #k); return -1; } \
    params->k = (float)d; \
} while (0);
    DDR_PARAMS(DDR_LOAD)
#undef DDR_LOAD
    if (params->progress_scale_m <= 0 || params->lateral_scale_m <= 0 || params->ttc_horizon_s <= 0 ||
        params->headway_s <= 0 || params->speed_tolerance_mps <= 0 || params->overspeed_scale_mps <= 0 ||
        params->jerk_scale_mps3 <= 0 || params->steering_change_scale_rad <= 0 || params->goal_ramp_m <= 0 ||
        params->road_floor > 1 || params->speed_factor_floor > 1 || params->jerk_share > 1 ||
        params->lead_min_heading_cos > 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid DDR-v1 scale or mixture coefficient");
        return -1;
    }
    return 0;
}

static DDRLane ddr_match_lane(Drive *env, const Entity *ego, const DDRParams *p, int previous) {
    DDRLane best = {.lane = -1, .ux = ego->heading_x, .uy = ego->heading_y};
    float best_cost = INFINITY;
    int cell = getGridIndex(env, ego->x, ego->y);
    if (cell < 0)
        return best;
    GridMap *grid = env->grid_map;
    for (int i = 0; i < grid->neighbor_cache_count[cell]; ++i) {
        GridMapEntity ref = grid->neighbor_cache_entities[cell][i];
        const Entity *lane = &env->entities[ref.entity_idx];
        if (lane->type != ROAD_LANE)
            continue;
        int j = ref.geometry_idx;
        float dx = lane->traj_x[j + 1] - lane->traj_x[j], dy = lane->traj_y[j + 1] - lane->traj_y[j];
        float len = hypotf(dx, dy);
        if (len < 1e-4f)
            continue;
        float ux = dx / len, uy = dy / len;
        float rx = ego->x - lane->traj_x[j], ry = ego->y - lane->traj_y[j];
        float along = clip(rx * ux + ry * uy, 0, len);
        float distance = hypotf(rx - along * ux, ry - along * uy);
        if (distance > p->lane_match_radius_m)
            continue;
        float alignment = clip(ux * ego->heading_x + uy * ego->heading_y, -1, 1);
        float cost = distance + p->lane_direction_penalty_m * (1 - alignment);
        if (previous >= 0 && previous != ref.entity_idx)
            cost += p->lane_switch_penalty_m;
        if (cost < best_cost) {
            best_cost = cost;
            best = (DDRLane){ref.entity_idx, j, distance, alignment, ux, uy, along, len};
        }
    }
    return best;
}

static float ddr_curve_speed(const Drive *env, const DDRLane *match, const DDRParams *p) {
    if (match->lane < 0)
        return p->free_speed_mps;
    const Entity *lane = &env->entities[match->lane];
    float curvature = 0, arc = -match->along_segment;
    /* Turning angle over arc length, including both sides of the matched segment. */
    for (int j = match->segment; j < lane->array_size - 1 && arc <= p->curve_preview_m; ++j) {
        float dx = lane->traj_x[j + 1] - lane->traj_x[j], dy = lane->traj_y[j + 1] - lane->traj_y[j];
        float len = hypotf(dx, dy);
        if (j > 0 && len > 1e-4f) {
            float px = lane->traj_x[j] - lane->traj_x[j - 1], py = lane->traj_y[j] - lane->traj_y[j - 1];
            float plen = hypotf(px, py);
            if (plen > 1e-4f) {
                float angle = fabsf(atan2f(px * dy - py * dx, px * dx + py * dy));
                curvature = fmaxf(curvature, 2 * angle / (plen + len));
            }
        }
        arc += len;
    }
    return curvature > 1e-6f ? fminf(p->free_speed_mps, sqrtf(p->comfort_lateral_accel_mps2 / curvature))
                             : p->free_speed_mps;
}

static float ddr_extent(const Entity *vehicle, float x, float y) {
    return .5f * (vehicle->length * fabsf(vehicle->heading_x * x + vehicle->heading_y * y) +
                  vehicle->width * fabsf(-vehicle->heading_y * x + vehicle->heading_x * y));
}

/* Continuous swept oriented rectangles. On every separating axis the overlap time
   intervals must intersect. Parallel passing and receding cars need no proximity penalty. */
static float ddr_ttc(const Entity *ego, const Entity *other, float dx, float dy, float dvx, float dvy,
                     float horizon) {
    float enter = 0, leave = horizon;
    const float axes[4][2] = {{ego->heading_x, ego->heading_y},
                              {-ego->heading_y, ego->heading_x},
                              {other->heading_x, other->heading_y},
                              {-other->heading_y, other->heading_x}};
    for (int i = 0; i < 4; ++i) {
        float x = axes[i][0], y = axes[i][1], pos = dx * x + dy * y, speed = dvx * x + dvy * y;
        float radius = ddr_extent(ego, x, y) + ddr_extent(other, x, y);
        if (fabsf(speed) < 1e-6f) {
            if (fabsf(pos) > radius)
                return INFINITY;
        } else {
            float t0 = (-radius - pos) / speed, t1 = (radius - pos) / speed;
            enter = fmaxf(enter, fminf(t0, t1));
            leave = fminf(leave, fmaxf(t0, t1));
            if (enter > leave)
                return INFINITY;
        }
    }
    return enter;
}

static void ddr_traffic(const Drive *env, const Entity *ego, const DDRLane *lane, const DDRParams *p,
                        float vx, float vy, float *min_ttc, float *lead_limit) {
    *min_ttc = INFINITY;
    *lead_limit = p->free_speed_mps;
    float ux = lane->ux, uy = lane->uy;
    if (lane->lane < 0 || lane->alignment <= 0) {
        ux = ego->heading_x;
        uy = ego->heading_y;
    }
    for (int i = 0; i < env->expert_static_agent_count; ++i) {
        const Entity *other = &env->entities[env->expert_static_agent_indices[i]];
        if (!other->valid || other->type != VEHICLE || other->removed || other->respawn_timestep != -1 ||
            other->x == INVALID_POSITION || other->length <= 0 || other->width <= 0)
            continue;
        float dx = other->x - ego->x, dy = other->y - ego->y, dvx = other->vx - vx, dvy = other->vy - vy;
        float bound = p->ttc_horizon_s * hypotf(dvx, dvy) +
                      .5f * (ego->length + ego->width + other->length + other->width);
        if (dx * dx + dy * dy <= bound * bound) {
            *min_ttc = fminf(*min_ttc, ddr_ttc(ego, other, dx, dy, dvx, dvy, p->ttc_horizon_s));
        }
        float ahead = dx * ux + dy * uy;
        if (ahead <= 0 || ux * other->heading_x + uy * other->heading_y < p->lead_min_heading_cos)
            continue;
        float lateral = fabsf(-dx * uy + dy * ux);
        if (lateral > ddr_extent(ego, -uy, ux) + ddr_extent(other, -uy, ux) + p->lead_lateral_margin_m)
            continue;
        float gap = fmaxf(0, ahead - ddr_extent(ego, ux, uy) - ddr_extent(other, ux, uy));
        float front_speed = other->vx * ux + other->vy * uy, ego_speed = fmaxf(0, vx * ux + vy * uy);
        float limit = front_speed + (gap - p->standstill_gap_m - ego_speed * p->headway_s) / p->headway_s;
        *lead_limit = fminf(*lead_limit, fmaxf(0, limit));
    }
}

typedef struct {
    float distance, x, y, signed_speed, heading_x, heading_y;
} DDRBefore;

static void ddr_compute(Drive *env, const Entity *ego, const DDRBefore *prev, float start_distance,
                        float distance, float steering, bool goal, bool collision, bool offroad,
                        const DDRParams *p, DDRHistory *history, float *v) {
    /* GOAL_STOP clears velocity after movement. Recover the just-executed motion at that boundary. */
    float vx = goal ? (ego->x - prev->x) / env->dt : ego->vx,
          vy = goal ? (ego->y - prev->y) / env->dt : ego->vy;
    float speed = hypotf(vx, vy),
          signed_speed = copysignf(speed, vx * prev->heading_x + vy * prev->heading_y);
    float accel = (signed_speed - prev->signed_speed) / env->dt;
    float jerk = history->has_control_history ? (accel - history->acceleration) / env->dt : 0;
    float delta = history->has_control_history ? steering - history->steering : 0;
    DDRLane lane = ddr_match_lane(env, ego, p, history->previous_lane);
    float curve = ddr_curve_speed(env, &lane, p), ttc, lead;
    ddr_traffic(env, ego, &lane, p, vx, vy, &ttc, &lead);
    float reference = fminf(p->free_speed_mps, fminf(curve, lead));
    float risk = clip((p->ttc_horizon_s - ttc) / p->ttc_horizon_s, 0, 1);
    risk *= risk;
    float e = lane.distance / p->lateral_scale_m;
    float road = p->road_floor;
    if (lane.lane >= 0)
        road += (1 - p->road_floor) * expf(-e * e) * fmaxf(0, lane.alignment);
    if (offroad)
        road = 0;
    float progress = clip((prev->distance - distance) / p->progress_scale_m, -1, 1);
    float dv = (speed - reference) / (p->speed_tolerance_mps + p->speed_tolerance_ratio * reference);
    float speed_score = expf(-dv * dv);
    float excess = clip((speed - reference) / p->overspeed_scale_mps, 0, 1);
    float cj = clip(fabsf(jerk) / p->jerk_scale_mps3, 0, 1),
          cs = clip(fabsf(delta) / p->steering_change_scale_rad, 0, 1);
    float comfort = p->jerk_share * cj * cj + (1 - p->jerk_share) * cs * cs;
    float drive = p->drive_weight * progress * road * (1 - risk) *
                  (p->speed_factor_floor + (1 - p->speed_factor_floor) * speed_score);
    if (collision || offroad)
        drive = fminf(0, drive);
    history->unsafe |= collision || offroad;
    v[DDR_progress] = progress;
    v[DDR_road] = road;
    v[DDR_safety] = 1 - risk;
    v[DDR_speed_score] = speed_score;
    v[DDR_risk_cost] = risk;
    v[DDR_overspeed_cost] = excess * excess;
    v[DDR_comfort_cost] = comfort;
    v[DDR_drive_reward] = drive;
    v[DDR_risk_reward] = -p->risk_weight * risk;
    v[DDR_speed_reward] = -p->speed_weight * excess * excess;
    v[DDR_comfort_reward] = -p->comfort_weight * comfort;
    v[DDR_goal_reward] =
        (goal && !history->unsafe)
            ? p->goal_weight * clip((start_distance - env->goal_radius) / p->goal_ramp_m, 0, 1)
            : 0;
    v[DDR_collision_reward] = collision ? -p->collision_weight : 0;
    v[DDR_offroad_reward] = offroad ? -p->offroad_weight : 0;
    float total = 0;
    for (int j = DDR_drive_reward; j <= DDR_offroad_reward; ++j)
        total += v[j];
    v[DDR_training_reward] = total;
    v[DDR_native_reward] = env->rewards[0];
    v[DDR_speed_mps] = speed;
    v[DDR_reference_speed_mps] = reference;
    v[DDR_curve_speed_mps] = curve;
    v[DDR_lead_speed_limit_mps] = lead;
    v[DDR_ttc_capped_s] = fminf(ttc, p->ttc_horizon_s);
    v[DDR_lane_found] = (float)(lane.lane >= 0);
    v[DDR_threat] = (float)(ttc < p->ttc_horizon_s);
    v[DDR_longitudinal_jerk] = jerk;
    v[DDR_steering_change] = delta;
    history->previous_lane = lane.lane;
    history->acceleration = accel;
    history->steering = steering;
    history->has_control_history = true;
}
#endif
