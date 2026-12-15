import json,sys
b=json.load(open('../results/devloop/r7_base_cfg.json'))[0]
ba=json.load(open('../results/devloop/r7_base_ar_cfg.json'))[0]
def mk(name,**kw):
    for suf,base in (('',b),('_ar',ba)):
        d=dict(base); d.update(kw); json.dump([d],open(f'../results/devloop/r7e_cfgs/{name}{suf}.json','w'))
if __name__=='__main__':
    exec(open('experiments/r7e_cfgdefs.py').read())
