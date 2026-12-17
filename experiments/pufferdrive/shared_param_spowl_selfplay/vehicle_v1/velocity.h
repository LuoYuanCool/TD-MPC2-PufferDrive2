// The binary alone does not certify causal velocities at segment boundaries.
static inline float replay_component(float v, float now, float prev, float dt) {
    float backward=(now-prev)/dt;
    if (!isfinite(v) || fabsf(v-backward)>1.e-3f || (v==0 && backward!=0)) return backward;
    return v;
}
static inline void set_replay_velocity(Entity *e,int t,float dt) {
    if (e->valid && t>0 && e->traj_valid[t-1]) {
        e->vx=replay_component(e->traj_vx[t],e->traj_x[t],e->traj_x[t-1],dt);
        e->vy=replay_component(e->traj_vy[t],e->traj_y[t],e->traj_y[t-1],dt);
        e->vz=replay_component(e->traj_vz[t],e->traj_z[t],e->traj_z[t-1],dt);
    } else {
        e->vx=e->vy=e->vz=0.f;
    }
}
