"""Validate the three Step 4.1 audit streams before authorizing interventions."""
from setup4 import RESULTS,read,save

def main():
    audit=read(RESULTS/"step4_1_offline.json")
    native=read(RESULTS/"step4_1_native_semantics.json")
    graph=read(RESULTS/"step4_1_cuda_graph.json")
    assert all(x["status"]=="PASS" for x in (audit,native,graph))
    assert audit["all_model_optimizer_and_scale_versions_unchanged"]
    assert len(native["archives"])==16 and native["episodes"]==256
    assert native["transitions"]["native_goal_mismatches"]==0
    assert audit["gradient_stability"]["replay"]["reached_goal_disagreements"]==0
    output=dict(status="PASS",offline=audit,native=native,cuda_graph=graph)
    mask=RESULTS/"step4_1_mask_contract.json"
    if mask.exists():
        output["mask_contract"]=read(mask)
        assert output["mask_contract"]["status"]=="PASS"
    save(RESULTS/"step4_1_diagnostics.json",output)
    print("All Step 4.1 checks merged. Step 4.2 is authorized.")

if __name__=="__main__":
    main()
