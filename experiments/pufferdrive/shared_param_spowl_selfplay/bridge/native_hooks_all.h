/* Per-agent native lifecycle observer capturing pre-respawn / pre-reset observations for ALL active slots. */
typedef struct {
    int event, reached, time_limit, terminal, truncated, captured;
    float speed, distance, reward, native_log_return;
} TripStepAll;

typedef struct {
    int cap, width;
    const unsigned char *slot_mask;
    float *next;
    TripStepAll *steps;
} TripObserverAll;

static _Thread_local TripObserverAll *watch_all = NULL;

static void save_all_observations(Drive *env) {
    TripObserverAll *w = watch_all;
    if (!w) return;
    int need = 0;
    int n = env->active_agent_count < w->cap ? env->active_agent_count : w->cap;
    for (int s = 0; s < n; ++s) {
        if (w->slot_mask[s] && !w->steps[s].captured) {
            need = 1;
            break;
        }
    }
    if (!need) return;
    /* Single pre-reset compute_observations shared by all uncaptured active slots. */
    compute_observations(env);
    for (int s = 0; s < n; ++s) {
        if (w->slot_mask[s] && !w->steps[s].captured) {
            memcpy(w->next + s * w->width, env->observations + s * w->width, w->width * sizeof(float));
            w->steps[s].captured = 1;
        }
    }
}

static void record_all_agents(Drive *env) {
    TripObserverAll *w = watch_all;
    if (!w) return;
    int n = env->active_agent_count < w->cap ? env->active_agent_count : w->cap;
    int time_limit = (env->timestep + 1 >= env->episode_length);
    int any_reached = 0;
    int originals_remaining_after_respawn = 0;

    for (int s = 0; s < env->active_agent_count; ++s) {
        Entity *e = &env->entities[env->active_agent_indices[s]];
        int reached = e->metrics_array[REACHED_GOAL_IDX] > 0.0f;
        if (reached) any_reached = 1;
        /* Predict whether early termination will trigger after GOAL_RESPAWN increments respawn_count. */
        int future_respawn_count = e->respawn_count + ((env->goal_behavior == GOAL_RESPAWN && reached) ? 1 : 0);
        if (future_respawn_count == 0) originals_remaining_after_respawn = 1;

        if (s < w->cap && w->slot_mask[s]) {
            TripStepAll *st = &w->steps[s];
            st->event = e->collision_state;
            st->reached = reached;
            st->speed = hypotf(e->vx, e->vy);
            st->distance = hypotf(e->goal_position_x - e->x, e->goal_position_y - e->y);
            st->native_log_return = env->logs[s].episode_return;
            st->time_limit = time_limit;
        }
    }

    int will_scene_reset = time_limit || (!originals_remaining_after_respawn && env->termination_mode == 1);
    if (any_reached || will_scene_reset) {
        /* Capture ONE unified pre-respawn & pre-reset observation snapshot before ANY respawn or c_reset! */
        compute_observations(env);
        for (int s = 0; s < n; ++s) {
            if (!w->slot_mask[s]) continue;
            if (w->steps[s].reached || will_scene_reset) {
                memcpy(w->next + s * w->width, env->observations + s * w->width, w->width * sizeof(float));
                w->steps[s].captured = 1;
            }
        }
    }
}
