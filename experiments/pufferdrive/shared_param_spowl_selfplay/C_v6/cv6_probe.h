/* Controlled Classic, using the same motion and measurement functions as training.
   0 straight, 1 forward lead, 2 bend, 3 lead reaching its goal (forward
   order), 4 same lead reaches its goal (reverse order), 5 speed sweep. */
API int cv6_probe(const DDRParams *params, int route,int scenario,float d0,float speed,float accel,
                  float *rows,float *reached) {
    Entity es[3]={{0}};
    int active[]={0,1};
    float rewards[2]={0}, actions[4]={0};
    float xs[3]={-10.f,0.f,300.f}, ys[3]={0.f,0.f,0.f};
    GridMapEntity segment={2,1}, *m=&segment;
    int count=1;
    GridMap grid={.top_left_x=-1,.top_left_y=3,.bottom_right_x=3,.bottom_right_y=-1,
                  .grid_cols=1,.grid_rows=1,.neighbor_cache_count=&count,.neighbor_cache_entities=&m};
    int n=(scenario==1 || scenario==3 || scenario==4) ? 2:1;
    Drive scene={.active_agent_count=n,.active_agent_indices=active,
                 .entities=es,.grid_map=&grid,.rewards=rewards,.actions=actions,.dt=.1f,.goal_radius=2.f,
                 .episode_length=91,.goal_speed=100.f,.dynamics_model=CLASSIC,.action_type=1};
    es[0]=(Entity){.x=0,.y=0,.vx=speed,.heading_x=1.f,.valid=1,.length=4.f,.width=1.8f,
                   .respawn_timestep=-1,.goal_position_x=d0,.type=VEHICLE};
    es[1]=es[0];
    es[1].x=12.f;
    es[1].vx=8.f;
    es[1].goal_position_x=scenario==1 ? 290.f:13.f;
    es[2]=(Entity){.type=ROAD_LANE,.traj_x=xs,.traj_y=ys,.array_size=3};
    if (scenario==2) { xs[0]=-3; ys[0]=-4; xs[2]=5; }
    DDRParams p=*params;
    p.route=route;
    p.rescore=0;
    unsigned char mask[2]={1,1};
    DDRBefore pre[2];
    RewardLife lives[2]={0};
    float checks[12]={0}, other[2*DDR_COUNT]={0};
    RewardWatchAll watch={2,mask,pre,&p,lives,other,checks};
    ddr_watch_all=&watch;
    int steps=0;
    for (int t=0;t<90;t++) {
        scene.timestep=t+1;
        if (scenario==0 && accel<0.f && es[0].vx<=10.0001f) accel=0.f;
        actions[0]=accel/ACCELERATION_VALUES[6];
        for (int s=0;s<n;s++) {
            Entity *e=&es[s];
            float d=fabsf(e->goal_position_x-e->x);
            pre[s]=(DDRBefore){d,e->x,e->y,e->vx,e->heading_x,e->heading_y};
            if (!t) {
                lives[s]=(RewardLife){.history={.previous_lane=-1},.start_distance=d,.initialized=1,.v0=e->vx,
                                      .v_base=cv6_initial(d,scene.goal_radius,9.f,e->vx)};
            }
            move_dynamics(&scene,s,s);
        }
        /* One synthetic continuous road segment always overlaps the ego's grid cell. */
        grid.top_left_x=es[0].x-1;
        grid.bottom_right_x=es[0].x+3;
        cv6_capture_motion(&scene);
        for (int j=0;j<n;j++) {
            int s=scenario==4 ? 1-j:j;
            Entity *e=&es[s];
            float d=fabsf(e->goal_position_x-e->x);
            bool goal=d<scene.goal_radius && hypotf(e->vx,e->vy)<=scene.goal_speed;
            measure_ddr_all(&scene,s,s,d,goal);
            if (goal) e->vx=e->vy=0.f;
        }
        memcpy(rows+steps*DDR_COUNT,other,DDR_COUNT*sizeof(float));
        reached[steps++]=checks[3];
        if (checks[3] || scenario!=0) break;
    }
    ddr_watch_all=NULL;
    return steps;
}
