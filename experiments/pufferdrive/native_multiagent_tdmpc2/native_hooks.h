/* Read the target at native lifecycle boundaries, before respawn can replace its observation. */
typedef struct {
    int event, reached, time_limit, terminal, truncated, captured;
    float speed, distance, reward, native_log_return;
} TripStep;
typedef struct {
    int slot, width;
    float *next;
    TripStep *step;
} TripObserver;
static _Thread_local TripObserver *watch;

static void save_target_observation(Drive *env) {
    if (watch->step->captured) return;
    /* This is the official observation generator. c_step subsequently writes the live
       observation after processing all respawns or the scene reset. */
    compute_observations(env);
    memcpy(watch->next, env->observations + watch->slot * watch->width, watch->width * sizeof(float));
    watch->step->captured = 1;
}

static void record_target(Drive *env) {
    Entity *e = &env->entities[env->active_agent_indices[watch->slot]];
    TripStep *s = watch->step;
    s->event = e->collision_state;
    s->reached = e->metrics_array[REACHED_GOAL_IDX] > 0.0f;
    s->speed = hypotf(e->vx, e->vy);
    s->distance = hypotf(e->goal_position_x - e->x, e->goal_position_y - e->y);
    s->native_log_return = env->logs[watch->slot].episode_return;
    s->time_limit = (env->timestep + 1 >= env->episode_length);
    if (s->reached) save_target_observation(env);
}
