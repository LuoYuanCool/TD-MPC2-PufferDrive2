/* Per-agent DDR-v1 hook: removes single-target filter and tracks independent RewardLife per active slot. */
#include <Python.h>
#include <float.h>
#include "pufferdrive_ddr_v1.h"

typedef struct {
    DDRHistory history;
    float start_distance;
    int initialized;
} RewardLife;

typedef struct {
    int cap;
    const unsigned char *slot_mask;
    const DDRBefore *befores;
    const DDRParams *params;
    RewardLife *lives;
    float *rows;
    float *checks;
} RewardWatchAll;

static _Thread_local RewardWatchAll *ddr_watch_all = NULL;

static void measure_ddr_all(Drive *env, int slot, int entity_id, float distance, bool goal) {
    RewardWatchAll *w = ddr_watch_all;
    if (!w || slot < 0 || slot >= w->cap || !w->slot_mask[slot]) return;
    const Entity *ego = &env->entities[entity_id];
    /* Supply official scene's active and non-controlled traffic excluding this ego entity. */
    int others[MAX_AGENTS], n = 0;
    for (int i = 0; i < env->active_agent_count; ++i) {
        int k = env->active_agent_indices[i];
        if (k != entity_id) others[n++] = k;
    }
    for (int i = 0; i < env->static_agent_count; ++i) {
        int k = env->static_agent_indices[i];
        if (k != entity_id) others[n++] = k;
    }
    Drive view = *env;
    view.expert_static_agent_indices = others;
    view.expert_static_agent_count = n;
    view.rewards = &env->rewards[slot];
    float steering = ((float (*)[2])env->actions)[slot][1] * STEERING_VALUES[12];
    RewardLife *life = &w->lives[slot];
    float *row = w->rows + slot * DDR_COUNT;
    float *check = w->checks + slot * 6;
    check[1] = distance;
    check[3] = goal;
    check[4] = life->start_distance;
    check[5] = 1.0f;
    ddr_compute(&view, ego, &w->befores[slot], life->start_distance, distance, steering, goal,
                ego->collision_state == VEHICLE_COLLISION, ego->collision_state == OFFROAD,
                w->params, &life->history, row);
}
