#ifndef M4_READ_ONLY_EDGE_H
#define M4_READ_ONLY_EDGE_H
/* Called once per scene after motion, immediately before native metrics.
 * Only the private monitor is written. Join to the native event using the same
 * lane, slot and step. mon[slot][19] is the post-motion track id, [34] the
 * post-motion native tick. Vehicle collision takes priority over OFFROAD.
 *
 * Per-slot monitor columns:
 * 100 applicable (native position valid, non-pedestrian)
 * 101 ego cell (-1 outside)
 * 102 all entries in the native 25 cells, before truncation
 * 103 actual checkNeighbors size, 104 its ROAD_EDGE segment count
 * 105 all ROAD_EDGE segments in this map
 * 106 intersecting candidate segments, 107 intersecting full-map segments
 * 108..111 omitted intersecting segments by nonoverlapping reason:
 *   ego cell invalid, indexed midpoint outside neighborhood, capacity, other
 * 112..119 first omitted intersection in map order, only when 107 > 106:
 *   entity index, segment index, midpoint cell, cell dx and dy from ego,
 *   segment length (m), zero-based uncapped rank (-1 absent), midpoint
 *   distance to ego (m). Cell offsets are -999 for invalid cells.
 *
 * Each segment counts once, even when crossing two sides. Multiple missing
 * segments need not create a missed off-road event if another segment hit.
 */
enum { M4_EDGE_CAP = MAX_ENTITIES_PER_CELL * 25 };

static inline int m4_intersects(float box[4][2], const Entity *e, int j) {
    float p[2] = {e->traj_x[j], e->traj_y[j]};
    float q[2] = {e->traj_x[j+1], e->traj_y[j+1]};
    for (int k = 0; k < 4; ++k)
        if (check_line_intersection(box[k], box[(k+1)%4], p, q)) return 1;
    return 0;
}

/* With target = -1 count all entries. Otherwise find the exact uncapped
 * position of (target, geometry) using the native order of cells and entries. */
static int m4_neighborhood(const GridMap *g, int cell, int target, int geometry) {
    int n = 0;
    if (cell >= 0) {
        int x = cell % g->grid_cols, y = cell / g->grid_cols;
        for (int i = 0; i < 25; ++i) {
            int cx = x + collision_offsets[i][0], cy = y + collision_offsets[i][1];
            if (cx < 0 || cx >= g->grid_cols || cy < 0 || cy >= g->grid_rows) continue;
            int index = cy*g->grid_cols + cx, count = g->cell_entities_count[index];
            if (target >= 0) {
                const GridMapEntity *v = g->cells[index];
                for (int j = 0; j < count; ++j)
                    if (v[j].entity_idx == target && v[j].geometry_idx == geometry) return n+j;
            }
            n += count;
        }
    }
    return target < 0 ? n : -1;
}

static void m4_edges(Drive *env) {
    if (!mon) return;
    const GridMap *g = env->grid_map;
    for (int slot = 0; slot < env->active_agent_count; ++slot) {
        int ego = env->active_agent_indices[slot];
        const Entity *a = &env->entities[ego];
        float *r = mon[slot];
        memset(r + 100, 0, 20 * sizeof(float));
        r[101] = -1;
        for (int k = 112; k < 120; ++k) r[k] = -1;
        r[115] = r[116] = -999;
        if (a->x == INVALID_POSITION || a->type == PEDESTRIAN) continue;
        r[100] = 1;
        int cell = getGridIndex(env, a->x, a->y);
        r[101] = cell;
        r[102] = m4_neighborhood(g, cell, -1, -1);
        GridMapEntity candidates[M4_EDGE_CAP];
        int n = checkNeighbors(env, a->x, a->y, candidates, M4_EDGE_CAP, collision_offsets, 25);
        r[103] = n;

        /* Match compute_agent_metrics exactly: XY only, no height gate,
         * no lane-distance threshold, no containment or swept-volume test. */
        float hl = a->length / 2.0f, hw = a->width / 2.0f;
        float c = cosf(a->heading), s = sinf(a->heading);
        float box[4][2], xmin = INFINITY, xmax = -INFINITY, ymin = INFINITY, ymax = -INFINITY;
        for (int k = 0; k < 4; ++k) {
            box[k][0] = a->x + (offsets[k][0] * hl * c - offsets[k][1] * hw * s);
            box[k][1] = a->y + (offsets[k][0] * hl * s + offsets[k][1] * hw * c);
            xmin = fminf(xmin, box[k][0]); xmax = fmaxf(xmax, box[k][0]);
            ymin = fminf(ymin, box[k][1]); ymax = fmaxf(ymax, box[k][1]);
        }
        /* Count all hits on the candidate list independently of the full scan.
         * Native stops at the first, so only the indicator is an event test. */
        for (int i = 0; i < n; ++i) {
            int id = candidates[i].entity_idx;
            if (id < 0 || id == ego || env->entities[id].type != ROAD_EDGE) continue;
            ++r[104];
            r[106] += m4_intersects(box, &env->entities[id], candidates[i].geometry_idx);
        }
        for (int id = 0; id < env->num_entities; ++id) {
            const Entity *e = &env->entities[id];
            if (id == ego || e->type != ROAD_EDGE || e->array_size < 2) continue;
            r[105] += e->array_size - 1;
            for (int j = 0; j < e->array_size - 1; ++j) {
                /* Reject only strict AABB separation, implied by the first
                 * check in native check_line_intersection for every side. */
                float x0 = e->traj_x[j], x1 = e->traj_x[j+1];
                if ((x0 < xmin && x1 < xmin) || (x0 > xmax && x1 > xmax)) continue;
                float y0 = e->traj_y[j], y1 = e->traj_y[j+1];
                if ((y0 < ymin && y1 < ymin) || (y0 > ymax && y1 > ymax)) continue;
                if (!m4_intersects(box, e, j)) continue;
                ++r[107];
                int i = 0;
                while (i < n && (candidates[i].entity_idx != id || candidates[i].geometry_idx != j)) ++i;
                if (i < n) continue;

                float mx = (x0+x1)/2, my = (y0+y1)/2;
                int mid = getGridIndex(env, mx, my);
                int rank = m4_neighborhood(g, cell, id, j);
                int dx = -999, dy = -999;
                if (cell >= 0 && mid >= 0) {
                    dx = mid % g->grid_cols - cell % g->grid_cols;
                    dy = mid / g->grid_cols - cell / g->grid_cols;
                }
                if (cell < 0) ++r[108];
                else if (rank >= M4_EDGE_CAP) ++r[110];
                else if (rank < 0 && mid >= 0 && (abs(dx) > 2 || abs(dy) > 2)) ++r[109];
                else ++r[111];
                if (r[112] < 0) {
                    r[112] = id; r[113] = j; r[114] = mid;
                    r[115] = dx; r[116] = dy;
                    r[117] = hypotf(x1-x0, y1-y0); r[118] = rank;
                    r[119] = hypotf(mx-a->x, my-a->y);
                }
            }
        }
    }
}
#endif
