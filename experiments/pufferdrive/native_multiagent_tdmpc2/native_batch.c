#include "drive_observed.h"
#define API __attribute__((visibility("default")))

/* Same control list builder as the native map sampler, for explicitly selected WOMD maps. */
API int controllable_count(const char *path, int cap, int mode, int init_mode, int init_steps) {
    Drive probe = {.num_agents=cap, .max_controlled_agents=cap, .control_mode=mode,
                   .init_mode=init_mode, .init_steps=init_steps};
    probe.entities = load_map_binary(path, &probe);
    if (!probe.entities) return -1;
    set_means(&probe);
    set_active_agents(&probe);
    int count = probe.active_agent_count;
    for (int i=0; i<probe.num_entities; ++i) free_entity(&probe.entities[i]);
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
    for (int i=0; i<env->active_agent_count; ++i) {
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
                       hypotf(e->goal_position_x-e->x, e->goal_position_y-e->y)};
    return 1;
}

API void step_scenes(Drive **envs, int n, const int *targets, const unsigned char *enabled,
                     int width, float *next, TripStep *stats, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static) if(n > 1)
    for (int i=0; i<n; ++i) {
        TripStep *s = &stats[i];
        *s = (TripStep){0};
        if (!enabled[i]) continue;
        Drive *env = envs[i];
        int k = targets[i];
        TripObserver observer = {k, width, next + i*width, s};
        watch = &observer;
        c_step(env);
        if (!s->captured)
            memcpy(observer.next, env->observations + k*width, width*sizeof(float));
        s->reward = env->rewards[k];
        s->terminal = env->terminals[k] != 0;
        s->truncated = env->truncations[k] != 0;
        watch = NULL;
    }
}
