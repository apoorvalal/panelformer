"""Extract the fresh archival test panels, without loading any model or score.
Use the Panel Prior Python environment and a private copy of the archive.
python -B revision_test/cohort.py --mode lock     # once, before scoring
python -B revision_test/cohort.py --mode verify   # replay the extraction and hashes
"""
import argparse, csv, io, json, os, hashlib, zipfile, re
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

PLAN = Path(__file__).resolve().parents[1]
PRIOR = Path(os.environ.get('PANEL_PRIOR', PLAN.parent/'panel-prior'))
OUT = Path(os.environ.get('COHORT_DIR', PLAN/'work/revision-test/cohort'))
CORPUS = PRIOR / 'corpus'
LEDGER = PRIOR / 'huber100/ledger-extended.csv'
META = CORPUS / 'metadata/DiD-Replication-Library/index/INDEX.csv'
ARCHIVE = CORPUS / 'papers.csv'
def rows(p,k):
    return {r[k]: r for r in csv.DictReader(p.open())}
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
ledger,meta,archive=rows(LEDGER,'id'),rows(META,'paper_id'),rows(ARCHIVE,'id')
assert len(ledger)==262 and Counter(r['role'] for r in ledger.values())['sealed']==5
candidate = {int(k.split('-')[1]) for k,v in ledger.items() if v['role'].startswith('screen:')}
assert len(candidate)==118
# One specification per paper. Samples preserve all available untreated
# observations in the specified outcome and population, without rebalancing.
SPECS = {
 7:('housing-lawyers','count','Annual speculative home purchases among lawyers, the designated comparison group (datsource=1).'),
 45:('new-england-permits','rate','Municipal building permit rate, 1996–2003, the years with permit reports. Censor New Hampshire from 1999, the reform year. Other states remain unexposed.'),
 70:('india-business-lottery','level','Five rounds of reported household income. No public, revelation or incentive treatment. Censor lottery winners after the first round.'),
 137:('rajasthan-decoys','binary','Decoy report filed at each station visit. Ordinary control stations, censored from the first positive trained share.'),
 140:('pntr-violent-crime','log rate','Annual log violent crime per 1,000 by commuting zone from first reporting in 1990 until 1999, before permanent normal trade relations legislation.'),
 268:('odisha-cookstoves','fraction','Any good stove, averaged within household and survey wave in the two-lottery control group, using the deposited household key.'),
 294:('british-county-wages','log level','Annual log county wage in the repeal specification before 1875, the year of repeal.'),
 295:('italian-pardon','count','Monthly total reported offences by province (crime 78), through June 2006, before the July pardon.'),
 336:('brexit-services','log level','Quarterly continuous-trade log value by service and destination for UK exports outside the EEA. Require zero measured exposure in every quarter.'),
 512:('worker-gifts','count','Worker output in all eight baseline rounds before the gift intervention in Experiment 1.'),
 587:('mafia-administration','level','Province-year output before the first positive exposure to compulsory administration (CD), using the full recorded exposure history from 1987.'),
}
from cohort_add import SPECS_MORE, other
SPECS.update(SPECS_MORE)
def open_zip(i):
    k=f'aeraej-{i}'
    assert i in candidate and ledger[k]['role'].startswith('screen:')
    a=archive[k]
    assert a['zip_check']=='verified' and a['restriction']=='none'
    assert a['package_terms'] in {'aea_standard','repository_default_presumed'}
    assert a['replication']!='restricted inputs'
    z=CORPUS/'mac/DiD-Replication-Library'/a['zip']
    assert z.stat().st_size==int(a['zip_bytes']) and sha(z)==a['zip_sha256']
    return zipfile.ZipFile(z)
def read(z,suffix,cols,**kw):
    match=[f for f in z.namelist() if f.lower().endswith(suffix.lower()) and not Path(f).name.startswith('._')]
    assert len(match)==1,(suffix,match)
    with z.open(match[0]) as f:
        if suffix.lower().endswith('.dta'):
            return pd.read_stata(f,convert_dates=False,convert_categoricals=False,columns=cols.split(),**kw)
        return pd.read_csv(f,usecols=cols.split(),**kw)
def panel(x,u,t,y,exposure=None):
    """No interpolation. Keep natural gaps and censor permanently, including reversals."""
    if isinstance(u,list):
        assert not x[u].isna().any().any()
        x=x.assign(unit_key=x.groupby(u).ngroup())
        u='unit_key'
    assert x[u].notna().all() and x[t].notna().all()
    assert not x.duplicated([u,t]).any()
    mat=x.pivot(index=u,columns=t,values=y).sort_index(axis=0).sort_index(axis=1)
    a=np.zeros(mat.shape,dtype=bool)
    if exposure is not None:
        assert exposure.index.equals(x.index) and not exposure.isna().any()
        when=x.loc[exposure].groupby(u)[t].min()
        a=mat.columns.to_numpy()[None,:]>=when.reindex(mat.index).to_numpy()[:,None]
    mat=mat.to_numpy(dtype=np.float64,copy=True)
    assert not np.isinf(mat).any()
    mat[a]=np.nan
    # Preserve all rows, including units with no recorded untreated outcomes.
    return dict(y=mat,actual=a,dates=np.asarray(sorted(x[t].unique()),dtype=str))
def extract(i,z):
    if i==7:
        d=read(z,'personyear_transactions_panel.dta','keyident year datsource numbuy_spec')
        assert d.groupby('keyident').datsource.nunique().eq(1).all()
        return panel(d[d.datsource.eq(1)],'keyident','year','numbuy_spec')
    if i==45:
        d=read(z,'cap_invest.dta','nhid state year pisfgc_build')
        assert d.groupby('nhid').state.nunique().eq(1).all() and d.state.notna().all()
        d['year']=d.year.astype(int)+1900
        assert not d.loc[d.year.lt(1996),'pisfgc_build'].notna().any()
        data=panel(d,'nhid','year','pisfgc_build',d.state.eq(33)&d.year.ge(1999))
        assert data['dates'].tolist()[:4]==['1992','1993','1994','1995']
        return {k:v[...,4:] for k,v in data.items()}
    if i==70:
        assignments=read(z,'treatments and master trackers.dta','Id Public Revealed Incentives LotteryWinner')
        assignments=assignments.loc[assignments[['Public','Revealed','Incentives']].eq(0).all(axis=1)]
        assert assignments.LotteryWinner.isin([0,1]).all()
        # The published data repeat the same household income across business rows.
        income=[]
        for j,f in enumerate(['hhroster_21','credit1','q18','q18','q18'],1):
            x=read(z,f'Survey Round {j}.dta','Id '+f)
            assert x.groupby('Id')[f].nunique().max()==1
            income.append(x.groupby('Id')[f].first().rename('income').reset_index().assign(wave=j))
        d=pd.concat(income,ignore_index=True).merge(assignments,on='Id',validate='many_to_one')
        return panel(d,'Id','wave','income',d.LotteryWinner.eq(1) & d.wave.ge(2))
    if i==137:
        d=read(z,'AllDecoys.dta','ps_code numvisits percenttrained_post control speccontrol filed')
        d=d.loc[d.control.eq(1)&d.speccontrol.eq(0)]
        return panel(d,'ps_code','numvisits','filed',d.percenttrained_post.ne(0))
    if i==140:
        d=read(z,'PNTR_crime.dta','yr czone lncrm_violent_pc1000')
        assert not d.loc[d.yr.lt(1990),'lncrm_violent_pc1000'].notna().any()
        return panel(d.loc[d.yr.between(1990,1999)],'czone','yr','lncrm_violent_pc1000')
    if i==268:
        d=read(z,'StoveVar_MoOwnStove_Replication.dta','hhid_M treatment Lottery1 Lottery2 survey anystove')
        assert d.groupby('hhid_M').treatment.nunique().max()==1
        d=d.loc[d.hhid_M.notna() & d.treatment.eq(0)&d.Lottery1.eq(0)&d.Lottery2.eq(0)].copy()
        # StoveVar-MonthsOwnedStove_Replication.do, local survey (ties in median month).
        order=['mar07','CMS1','CHS','SS1','CMS2','ML','SS2','EL']
        assert set(d.survey)==set(order)
        d['wave']=d.survey.map({s:j+1 for j,s in enumerate(order)})
        d=d.groupby(['hhid_M','wave'],as_index=False).anystove.mean()
        return panel(d,'hhid_M','wave','anystove')
    if i==294:
        d=read(z,'repeal-data.dta','county year logcountywage')
        return panel(d[d.year.lt(1875)],'county','year','logcountywage')
    if i==295:
        d=read(z,'monthly_data_0408.dta','year month crimeid prov_name crime_number')
        d=d.loc[d.crimeid.eq(78)].copy()
        d['province']=d.prov_name.str.strip().str.upper()
        d['period']=d.year.astype(int)*100+d.month
        assert d.province.nunique()==103
        return panel(d.loc[d.period.lt(200607)],'province','period','crime_number')
    if i==336:
        d=read(z,'brexit_services_main_sample.dta','I J S year quarter gb_x eea_m ln_mfn_risk_c1_x_me log_value_cont')
        d=d.loc[d.gb_x.eq(1)&d.eea_m.eq(0)].copy()
        assert d.ln_mfn_risk_c1_x_me.eq(0).all()
        d['period']=d.year*10+d.quarter
        return panel(d,['I','J','S'],'period','log_value_cont')
    if i==512:
        out=['s'+str(t)+'_output' for t in range(1,9)]
        d=read(z,'Gift ExchangeFinalDataFromGS copy.csv','id '+' '.join(out),na_values=['did not participate'])
        d=d.melt(id_vars=['id'],value_vars=out,var_name='round',value_name='output')
        d['round']=d['round'].str[1].astype(int)
        return panel(d,'id','round','output')
    if i==587:
        d=read(z,'ACCOSI_AER_DATA_MAFIA_PUBLIC_SPENDING.dta','Id Year Y CD CD_S1 CD_S2')
        d=d.loc[d.Year.ge(1987)]
        return panel(d,'Id','Year','Y',~d[['CD','CD_S1','CD_S2']].eq(0).all(axis=1))
    return other(i,z,read,panel)
def run(mode):
    os.umask(0o077)
    (OUT/'panels').mkdir(parents=True,exist_ok=True)
    lock=OUT/'manifest.csv'
    if lock.exists() and mode!='verify': raise FileExistsError(lock)
    from cohort_ledger import ledger_csv
    decisions=ledger_csv(ledger, SPECS)
    rows_out=[]
    for i,(source,support,description) in sorted(SPECS.items()):
        paper='aeraej-'+str(i)
        with open_zip(i) as z: obj=extract(i,z)
        n,t=obj['y'].shape
        a=obj['actual'];y=obj['y']
        assert not np.any(a & np.isfinite(y)) and (np.diff(a.astype(int),axis=1)>=0).all()
        observed=np.isfinite(y).sum()
        m=meta[paper]
        path=f'panels/{paper}.npz'
        b=io.BytesIO();np.savez_compressed(b,**obj)
        digest=hashlib.sha256(b.getvalue()).hexdigest()
        print(i,n,t,observed,'adopters',a[:,-1].sum(),flush=True)
        if mode=='verify':
            assert digest==sha(OUT/path)
        else:
            (OUT/path).write_bytes(b.getvalue())
        rows_out.append(dict(paper=paper,source=source,**{k:m[k] for k in ('doi','authors','year','title','package_doi')},n=n,t=t,observed=observed,empty_rows=int((~np.isfinite(y).any(1)).sum()),empty_dates=int((~np.isfinite(y).any(0)).sum()),pre_collection_years={45:4,140:20}.get(i,0),description=description,support=support,path=path,sha256=digest,zip_sha256=archive[paper]['zip_sha256']))
    write=io.StringIO()
    writer=csv.DictWriter(write,fieldnames=list(rows_out[0]));writer.writeheader();writer.writerows(rows_out)
    data=write.getvalue().encode()
    if mode=='verify':
        assert lock.read_bytes()==data
    elif mode=='draft':
        (OUT/'draft.csv').write_bytes(data)
    else:
        assert all(10<=r['n']<10000 and 5<=r['t']<100 for r in rows_out)
        assert all(len({r[k] for r in rows_out})==len(rows_out) for k in ['paper','source','doi','sha256','zip_sha256'])
        (OUT/'selection.csv').write_bytes(decisions)
        lock.write_bytes(data)
    if mode!='draft':
        assert (OUT/'selection.csv').read_bytes()==decisions
        deps={p.name:sha(p) for p in [LEDGER,META,ARCHIVE,*sorted((PLAN/'revision_test').glob('cohort*.py')),lock,OUT/'selection.csv']}
        record=dict(files=deps,rule='All mapped eligible sources, no scoring or model choice. 10 <= N < 10000, 5 <= T < 100, no row or time subsampling. Censor at first original exposure. Retain all rows and dates, including empty margins, in each defined study window. Permit reports start in 1996, crime reports in 1990.',papers=[r['paper'] for r in rows_out])
        if mode=='lock':
            (OUT/'lock.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
            for p in [lock,OUT/'selection.csv',OUT/'lock.json',*(OUT/r['path'] for r in rows_out)]:p.chmod(0o400)
        assert record==json.loads((OUT/'lock.json').read_text())
        print(sha(lock))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['draft','lock','verify'],default='draft')
    run(parser.parse_args().mode)
