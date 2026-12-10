/* Independent per-agent multiagent DDR-v1 bridge (zero modification to vendor/PufferDrive). */
#include "drive_observed_all.h"
#define API __attribute__((visibility("default")))

API int controllable_count(const char *path, int cap, int mode, int init_mode, int init_steps) {
    Drive probe = {.num_agents=cap, .max_controlled_agents=cap, .control_mode=mode,
                   .init_mode=init_mode, .init_steps=init_steps};
    probe.entities = load_map_binary(path, &probe);
    if (!probe.entities) return -1;
    set_means(&probe);
    set_active_agents(&probe);
    int count = probe.active_agent_count;
    for (int i = 0; i < probe.num_entities; ++i) free_entity(&probe.entities[i]);
    free(probe.entities);
    free(probe.active_agent_indices);
    free(probe.static_agent_indices);
    free(probe.expert_static_agent_indices);
    free(probe.tracks_to_predict_indices);
    return count;
}

typedef struct {
    int active, slot, track_id, entity_index, sdc_index, entity_type, expert, other;
    float initial_distance;
} Layout;

API int target_layout(Drive *env, Layout *layout) {
    int chosen = -1;
    for (int i = 0; i < env->active_agent_count; ++i) {
        int index = env->active_agent_indices[i];
        Entity *e = &env->entities[index];
        if (!e->traj_valid[env->init_steps]) continue;
        if (chosen < 0) chosen = i;
        if (index == env->sdc_track_index) { chosen = i; break; }
    }
    if (chosen < 0) return 0;
    int index = env->active_agent_indices[chosen];
    Entity *e = &env->entities[index];
    *layout = (Layout){env->active_agent_count, chosen, e->id, index, env->sdc_track_index, e->type,
                       env->expert_static_agent_count, env->static_agent_count,
                       hypotf(e->goal_position_x - e->x, e->goal_position_y - e->y)};
    return 1;
}

API int agent_slot_info(Drive *env, int cap, unsigned char *valid_mask, int *track_ids,
                        int *entity_indices, float *init_distances) {
    memset(valid_mask, 0, cap * sizeof(unsigned char));
    memset(track_ids, 0, cap * sizeof(int));
    memset(entity_indices, 0, cap * sizeof(int));
    memset(init_distances, 0, cap * sizeof(float));
    int n = env->active_agent_count < cap ? env->active_agent_count : cap;
    for (int s = 0; s < n; ++s) {
        int idx = env->active_agent_indices[s];
        Entity *e = &env->entities[idx];
        int valid = (e->traj_valid[env->init_steps] == 1) && isfinite(e->x) && isfinite(e->y)
                    && isfinite(e->goal_position_x) && isfinite(e->goal_position_y);
        valid_mask[s] = (unsigned char)(valid ? 1 : 0);
        track_ids[s] = e->id;
        entity_indices[s] = idx;
        init_distances[s] = valid ? hypotf(e->goal_position_x - e->x, e->goal_position_y - e->y) : 0.0f;
    }
    return env->active_agent_count;
}

API int reward_life_size(void) { return (int)sizeof(RewardLife); }
API int reward_params_size(void) { return (int)sizeof(DDRParams); }
API int reward_columns(void) { return DDR_COUNT; }
API const char *reward_column(int idx) {
#define FIELD(k) #k,
    static const char *fields[] = { DDR_COLUMNS(FIELD) };
#undef FIELD
    return fields[idx];
}
API int configure_ddr(PyObject *mapping, DDRParams *params) { return ddr_read_params(mapping, params); }

API void step_ddr_all(Drive **envs, int n, int cap, const unsigned char *env_enabled,
                      const unsigned char *slot_mask, int width, float *next_obs_all,
                      TripStepAll *stats_all, int threads, const DDRParams *params,
                      RewardLife *lives_all, float *components_all, float *checks_all) {
    #pragma omp parallel for num_threads(threads) schedule(static) if(n > 1)
    for (int i = 0; i < n; ++i) {
        TripStepAll *steps = stats_all + (size_t)i * cap;
        float *comp = components_all + (size_t)i * cap * DDR_COUNT;
        float *chk = checks_all + (size_t)i * cap * 6;
        float *next = next_obs_all + (size_t)i * cap * width;
        const unsigned char *mask = slot_mask + (size_t)i * cap;
        RewardLife *lives = lives_all + (size_t)i * cap;

        memset(steps, 0, (size_t)cap * sizeof(TripStepAll));
        memset(comp, 0, (size_t)cap * DDR_COUNT * sizeof(float));
        memset(chk, 0, (size_t)cap * 6 * sizeof(float));

        if (!env_enabled[i]) continue;
        Drive *env = envs[i];
        int active_n = env->active_agent_count < cap ? env->active_agent_count : cap;

        DDRBefore befores[MAX_AGENTS];
        memset(befores, 0, sizeof(befores));
        for (int s = 0; s < active_n; ++s) {
            if (!mask[s]) continue;
            Entity *e = &env->entities[env->active_agent_indices[s]];
            float distance = hypotf(e->goal_position_x - e->x, e->goal_position_y - e->y);
            RewardLife *life = &lives[s];
            float *c = chk + (size_t)s * 6;
            if (!life->initialized) {
                *life = (RewardLife){.history = {.previous_lane = -1}, .start_distance = distance, .initialized = 1};
                if (env->timestep == env->init_steps && e->respawn_timestep == -1)
                    life->history.unsafe = e->collision_state != 0;
                c[2] = 1.0f;
            }
            c[0] = distance;
            float velocity = copysignf(hypotf(e->vx, e->vy), e->vx * e->heading_x + e->vy * e->heading_y);
            befores[s] = (DDRBefore){distance, e->x, e->y, velocity, e->heading_x, e->heading_y};
        }

        TripObserverAll obs_watch = {cap, width, mask, next, steps};
        RewardWatchAll rew_watch = {cap, mask, befores, params, lives, comp, chk};
        watch_all = &obs_watch;
        ddr_watch_all = &rew_watch;
        c_step(env);
        watch_all = NULL;
        ddr_watch_all = NULL;

        for (int s = 0; s < active_n; ++s) {
            if (!mask[s]) continue;
            TripStepAll *st = &steps[s];
            if (!st->captured) {
                memcpy(next + (size_t)s * width, env->observations + (size_t)s * width, width * sizeof(float));
            }
            st->reward = env->rewards[s];
            st->terminal = env->terminals[s] != 0;
            st->truncated = env->truncations[s] != 0;
            comp[(size_t)s * DDR_COUNT + DDR_native_reward] = st->reward;
            if (st->terminal || st->truncated) {
                lives[s].initialized = 0;
            }
        }
    }
}
