"""write configs: r7d_mkcfg.py NAME vk act_L act_K [ar]  -> ../results/devloop/r7d_cfgs/NAME.json"""
import json, sys, os
base = json.load(open("../results/devloop/r7_base%s_cfg.json" % ("_ar" if len(sys.argv) > 5 and sys.argv[5] == "ar" else "")))[0]
name, vk, aL, aK = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
c = dict(base); c["v0"] = dict(veto="ar", vp=0, vn=800, vm=400, vstep=0.25, vq=0.85, vk=vk, vk0=8, vback=1.0, act_L=aL, act_K=aK)
if len(sys.argv) > 6 and sys.argv[6] != "-": c["v0"]["act_T"] = int(sys.argv[6])
if len(sys.argv) > 7: c["v0"]["vk_a"] = float(sys.argv[7])
os.makedirs("../results/devloop/r7d_cfgs", exist_ok=True)
json.dump([c], open(f"../results/devloop/r7d_cfgs/{name}.json", "w"))
print(name, c["v0"])
