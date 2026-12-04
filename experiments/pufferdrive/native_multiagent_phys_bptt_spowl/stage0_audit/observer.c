/* The build script includes this into an isolated copy of the native header. */
static _Thread_local int *audit_contact;
static _Thread_local int audit_target;

static int audit_actor(Drive *env, int row) {
    if (row < env->active_agent_count) return env->active_agent_indices[row];
    if (row < env->num_actors && env->static_agent_count > 0)
        return env->static_agent_indices[row - env->active_agent_count];
    return -1;
}

static void audit_collision(Drive *env, int ego, int selected) {
    if (!audit_contact || ego != audit_target || selected < 0) return;
    audit_contact[0]=env->entities[selected].id;
    audit_contact[1]=0;
    Entity *target=&env->entities[ego];
    for (int j=0; j<MAX_AGENTS; ++j) {
        int ix=audit_actor(env,j);
        if (ix<0 || ix==ego) continue;
        Entity *e=&env->entities[ix];
        float dx=e->x-target->x, dy=e->y-target->y;
        if (e->respawn_timestep == -1 && dx*dx+dy*dy <= 225.0f &&
            check_aabb_collision(target,e)) ++audit_contact[1];
    }
}
