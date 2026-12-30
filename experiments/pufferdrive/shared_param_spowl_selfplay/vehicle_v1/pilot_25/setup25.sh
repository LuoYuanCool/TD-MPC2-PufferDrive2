#!/usr/bin/env bash
set -eu
umask 077
test ! -e P25A
p=../pilot_24
mkdir -p history maps logs
cp "$p"/{cohorts17.py,worker22.py,audit20.py,proof.py,split.json} .
sed "s@ROOT = ROOT / os.environ.get('P20_CORR','')@ROOT = ROOT / os.environ['WORK']@" "$p"/collect17.py >collect17.py
sed "s@cache=Path(__file__).resolve().parent/'fast'/os.environ\['ARM'\]@cache=path.parent/'roll'@" "$p"/rolling.py >rolling.py
cp -r "$p"/cache/maps/. maps/
cp -r "$p"/cache/history/. history/
cp "$p"/tables/index.csv history/
cp "$p"/fast/Fpre.pt history/
cp "$p"/evidence/{Fsamples.jsonl,point.json,parent.json,index.json} evidence/
cp -r "$p"/rosters rosters
cp ../pilot_20/bulk/D/pairs/99000.pt history/archive99.pt
cp ../pilot_22/bulk/Common/pairs/100000.{pt,json,success.pt,trace.json,ce.json} history/
sha256sum history/*.pt >evidence/files.sha
ln -s "$(readlink -f ../resources)" resources
for w in P25A P25B T25A T25B;do
 mkdir -p "$w"/{cache,pilot_01/common/logs,logs,evidence,counts,tables,data} bulk/"$w"/{D,fast/{checkpoints,online,pairs}}
 ln -s "$(readlink -f bulk/"$w"/D)" "$w"/pilot_01/D
 ln -s "$(readlink -f bulk/"$w"/fast)" "$w"/fast
 ln -s ../../maps "$w"/cache/maps
 ln -s ../../history "$w"/cache/history
 ln -s ../rosters "$w"/rosters
 cp split.json "$w"/
 cp "$p"/P24C/pilot_01/{pilot_model.py,readout.py} "$w"/pilot_01/
 cp -r "$p"/P24C/pilot_01/configs "$w"/pilot_01/
 cp ../pilot_20/D/pilot_01/common/logs/complete.json "$w"/pilot_01/common/logs/
 for q in pilot_02_mppi pilot_03_actor pilot_04_collection pilot_05_ego;do
 mkdir -p "$w/$q/configs"
 cp "$p"/P24C/"$q"/*.py "$w/$q/"
 done
 cp evidence/{Fsamples.jsonl,point.json} "$w"/evidence/
done
chmod -R a-w history maps rosters
echo READY
