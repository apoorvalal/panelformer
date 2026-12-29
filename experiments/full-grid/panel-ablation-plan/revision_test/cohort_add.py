"""Pre-intervention samples and archival policy regimes identified from deposited code."""
import pandas as pd
import numpy as np
SPECS_MORE={
 15:('thai-household-consumption','level','Monthly consumption through month 23. The first admissible index health shock is month 27, with the three preceding months reserved for symptoms (author code 02_11a).'),
 133:('spanish-power-regime','level','Monthly mean of daily day-ahead sales minus final positions by firm group and technology through January 2013, before the February regime change.'),
 393:('czech-procurement','level','Contracting authority by month, mean number of bids for dated awards in the old-law file from 2004 to 2005, before the 2006 reform.'),
}
def other(i,z,read,panel):
    if i==15:
        d=read(z,'idio.dta','id month cons')
        return panel(d.loc[d.month.lt(24)],'id','month','cons')
    if i==133:
        rules=read(z,'reg_pricedifferential.dta','year month regulation')
        pre=rules.year.lt(2013)|(rules.year.eq(2013)&rules.month.le(1))
        assert rules.loc[pre,'regulation'].eq(0).all() and rules.loc[~pre,'regulation'].min()>0
        d=read(z,'overselling_firm_all.dta','year month day tech firm_code5 mwhDA mwhFI')
        d=d.loc[d.year.lt(2013)|(d.year.eq(2013)&d.month.le(1))].copy()
        d['period']=d.year.astype(int)*100+d.month
        d['gap']=d.mwhDA-d.mwhFI
        assert not d.duplicated(['firm_code5','tech','period','day']).any()
        d=d.groupby(['firm_code5','tech','period'],as_index=False).gap.mean()
        return panel(d,['firm_code5','tech'],'period','gap')
    if i==393:
        d=read(z,'procurements0506.csv','ic_zadavatele datum_uzavreni_smlouvy pocet_nabidek_vz',sep=';',encoding='latin1',dtype=str)
        dt=pd.to_datetime(d.datum_uzavreni_smlouvy,format='%d.%m.%Y',errors='coerce')
        d['period']=dt.dt.year*100+dt.dt.month
        d=d.loc[dt.dt.year.between(2004,2005)&d.ic_zadavatele.str.match(r'^\d{1,8}$')].copy()
        d['bids']=pd.to_numeric(d.pocet_nabidek_vz.replace({'.':None,'Ne':None}),errors='raise')
        d['authority']=d.ic_zadavatele.str.zfill(8)
        d=d.groupby(['authority','period'],as_index=False).bids.mean()
        return panel(d,'authority','period','bids')
    raise KeyError(i)
