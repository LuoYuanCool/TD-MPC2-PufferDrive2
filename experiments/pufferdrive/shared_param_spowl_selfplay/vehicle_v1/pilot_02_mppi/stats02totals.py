from stats02 import *
def total():
    v=json.load(open('train_reports/training.json'))
    t=v['T1']['period']['total']
    print(t['both_pools'],t['supervision']['all']['safety']['counts'])
    for k in ['frozen','final']:
        files=OUT/(k+'_cost.csv')
        if files.exists():
            x=pd.read_csv(files)
            print(x.groupby('label')[['plans','replacements','wall_s','decision_s']].sum().round(2).to_string())
    if (OUT/'pooled_descriptive.csv').is_file():
        d=pd.read_csv(OUT/'pooled_descriptive.csv')
        print(d[d.population.isin(['all','long'])][['label','population','n','safe_n','incident_n','dnf_n','first_off_n','offroad_n','collision_n','long_stop_n','speed','km','events_per_km']].round(3).to_string(index=False))
        f=pd.read_csv(OUT/'pooled_flows.csv');print(f[f.population=='all'].to_string(index=False))
if __name__=='__main__':total()
