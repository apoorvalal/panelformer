"""Archival selection ledger. Judgments on eligibility use study design and support only."""
import csv, io
REASONS = {
 2:'Full trading-pair grid exceeds unit ceiling; smaller samples select by realized trade.',
 3:'ZIP-level wetland exposure observed at only four dates.',
 29:'Only four annual dates precede WTO accession.',
 81:'Only four grade years precede the post-1993 incentive.',
 176:'Maddison historical GDP family also used by a previous source.',
 219:'Earlier OSHA press-release thresholds rule out interpreting pre-2009 years as unexposed.',
 256:'All experimental markets enter a subsidy arm by week five.',
 390:'At most four waves before recorded election exposure.',
 427:'Possible overlap in Italian municipal election records with a prior study.',
 524:'Authors include state appropriations in the private school comparison.',
 583:'No stable group with zero cost equalization grants.',
 603:'Insufficient untreated histories before own or spousal transfer.',
}
for ids,why in [
 ([47,162,333,591],'Potential shared source or close relation to previous empirical design.'),
 ([71,90,330,414],'Declared person or neighborhood panel exceeds unit ceiling.'),
 ([172,199,143],'Fewer than ten declared units.'),
 ([83],'Declared panel exceeds date ceiling.'),
 ([50,85,86,174,196,328,406,439,493,494,506,508,522,531,533,547,559,566,620,621,628],'No verified longitudinal untreated mapping from cross-sectional, repeated or event-time records.'),
 ([8,127,136,138,225,258,277,293,322,415,552,608,610,617],'No verified untreated regime for a descriptive, continuous-exposure or comparison design.'),
 ([554],'School file provides two survey waves.'),
]:
 for i in ids: REASONS[i]=why
def ledger_csv(ledger,specs):
 out=io.StringIO()
 w=csv.writer(out);w.writerow(['paper','prior_role','decision','reason','source','doi'])
 for k,v in sorted(ledger.items()):
    i=int(k.split('-')[1])
    status=v['role']
    take=status.startswith('screen:') and i in specs
    if take: reason='Direct archival outcome, verified no-exposure period or group, full untreated support.'
    elif status.startswith('screen:'): reason=REASONS.get(i,status.split(': ',1)[1])
    else: reason=status
    assert reason not in ('candidate','no clear exposure in adaptor','other format'),(k,reason)
    w.writerow([k,status,'include' if take else 'exclude',reason,specs[i][0] if take else v['source'],v['doi']])
 return out.getvalue().encode()
