int main(void) {
    check_order(1); check_order(0);
    int ok[]={1,1,1,1,1}, gap[]={1,1,0,1,1};
    float zz[5]={0}, ped[]={-4,-3.9,-3.8,-3.7,-3.6}, one[]={1,1,1,1,1};
    float bike[]={-8,-7.8,-7.6,-7.4,-7.2}, two[]={2,2,2,2,2};
    float other[]={30,30,30,30,30}, parked[]={-20,-20,-20,-20,-20};
    float replay[]={10,10.05,-10000,12,11.60}, v[]={3,0.5,999,2,-4};
    Entity e[6]={0};
    for (int i=0;i<6;i++)
        e[i]=(Entity){.type=VEHICLE,.array_size=5,.traj_valid=ok,.traj_x=zz,.traj_y=zz,
            .traj_z=zz,.traj_heading=zz,.traj_vx=zz,.traj_vy=zz,.traj_vz=zz,.width=2,.length=4,
            .goal_position_x=80};
    e[1].type=PEDESTRIAN;e[1].length=.6;e[1].traj_x=ped;e[1].traj_vx=one;
    e[2].type=CYCLIST;e[2].traj_x=bike;e[2].traj_vx=two;
    e[3].traj_x=replay;e[3].traj_valid=gap;e[3].traj_vx=v;e[3].mark_as_expert=1;
    e[4].traj_x=parked;e[4].goal_position_x=-20;
    e[5].traj_x=other;
    float obs[2*1121]={0}; Log logs[2]={0}; GridMap grid={0};
    Drive env={.entities=e,.num_objects=6,.num_entities=6,.num_agents=2,.sdc_track_index=0,
        .control_mode=CONTROL_VEHICLES,.init_mode=INIT_ALL_VALID,.dt=.1,.observations=obs,
        .logs=logs,.grid_map=&grid};
    set_active_agents(&env);
    assert(env.active_agent_count==2 && env.active_agent_indices[0]==0 && env.active_agent_indices[1]==5);
    assert(env.static_agent_count==4 && env.num_actors==6);
    c_reset(&env);
    printf("mode=%d allocated=%d background=%d replay=%d initial_v=%.2f\n", REPLAY_ENTRY_VELOCITY_VERIFIED,env.active_agent_count,env.static_agent_count,env.expert_static_agent_count,e[3].vx);
    const int speed=8+3*7+6;
    if (REPLAY_ENTRY_VELOCITY_VERIFIED>=0) {
        assert(env.expert_static_agent_count==(REV==2 ? 4 : 3));
        assert(fabsf(obs[speed]-(REPLAY_ENTRY_VELOCITY_VERIFIED?.03f:0)) < 1e-6);
    }
    advance(&env);compute_observations(&env);
    DDRParams p={.free_speed_mps=30,.ttc_horizon_s=3,.headway_s=1,.lead_min_heading_cos=.8};
    DDRLane lane={.lane=-1};
    float ttc,limit;
    ddr_traffic(&env,e,&lane,&p,0,0,&ttc,&limit);
    printf("t1 ped_x=%.1f bike_x=%.1f replay_v=%.1f actor=%.3f ddr_lead_limit=%.2f\n",e[1].x,e[2].x,e[3].vx,obs[speed],limit);
    if (REPLAY_ENTRY_VELOCITY_VERIFIED>=0) {
        assert(e[1].x==ped[1] && e[2].x==bike[1] && e[4].vx==0 && e[4].x==-20);
        assert(fabsf(obs[speed]-.005f)<1e-6f && fabsf(limit-6.55f)<1e-5f);
    } else {
        assert(e[1].x==ped[0] && e[2].x==bike[0] && e[3].vx==0 && fabsf(limit-6.05f)<1e-5f);
    }
    advance(&env);compute_observations(&env);
    assert(e[3].x==INVALID_POSITION && e[3].vx==0);
    if(REPLAY_ENTRY_VELOCITY_VERIFIED>=0) assert(!e[3].valid);
    // Same-process synthetic state copy. This does not test native_copy.
    Entity saved[6];
    memcpy(saved,e,sizeof(saved));
    int saved_tick = env.timestep;
    advance(&env);compute_observations(&env);
    float restored_x=e[3].x, restored_vx=e[3].vx;
    int restored_valid=e[3].valid;
    memcpy(e,saved,sizeof(saved));
    env.timestep = saved_tick;
    advance(&env);compute_observations(&env);
    assert(e[3].x==restored_x && e[3].vx==restored_vx && e[3].valid==restored_valid);
    assert(e[4].x==-20 && e[4].vx==0);
    printf("t3 restored=%d entry_speed=%.2f\n",e[3].x==12,e[3].vx);
    if(REPLAY_ENTRY_VELOCITY_VERIFIED>=0) assert(e[3].valid && e[3].x==12 && e[3].vx==(REPLAY_ENTRY_VELOCITY_VERIFIED?2:0));
    else assert(e[3].x==INVALID_POSITION);
    advance(&env);compute_observations(&env);
    if(REPLAY_ENTRY_VELOCITY_VERIFIED>=0) assert(fabsf(obs[speed]+.04)<1e-6);
    assert(e[4].x==-20 && e[4].vx==0);
    e[1].x=0;
    assert(collision_check(&env,0)==1 && collision_check(&env,1)==-1);
    printf("t4 actor=%.3f car_vs_ped=%d ped_vs_car=%d\n",obs[speed],collision_check(&env,0),collision_check(&env,1));
    c_reset(&env);
    e[3].x=INVALID_POSITION;e[3].removed=1;
    advance(&env);assert(e[3].x==INVALID_POSITION);
    free(env.active_agent_indices);free(env.static_agent_indices);free(env.expert_static_agent_indices);
    return 0;
}
