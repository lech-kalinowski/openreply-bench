"""Draw the four-model article and comparison figure (ReportLab)."""
import json
from pathlib import Path
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf"
OUT.mkdir(parents=True, exist_ok=True)
REPO = "https://github.com/lech-kalinowski/openreply-bench"

FONTDIR = Path(reportlab.__file__).parent / "fonts"
for face, filename in [('Regular','Vera.ttf'), ('Bold','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(face, str(FONTDIR / filename)))
NAVY, SEA, RUST, YELLOW = '#122D40', '#08776F', '#C84434', '#EDB747'
MUTED, HAIR, PALE, PAPER = '#465F6E', '#CAD8DC', '#ECF5F4', '#FFFFFF'
FACE, BOLD, SERIF = 'Regular','Bold','Times-Bold'


class Page:
    """Top-down coordinates; text positions denote baselines."""
    def __init__(self, path, width, height, title):
        self.c = Canvas(str(path), pagesize=(width, height), invariant=1, pageCompression=1)
        self.w, self.h = width, height
        self.c.setTitle(title)
        self.c.setAuthor('OpenReply Bench')
        self.box(0, 0, width, height, PAPER)

    def label(self, x, y, value, size=13, font=FACE, ink=NAVY, align='left', limit=None, url=None):
        value = str(value)
        length = pdfmetrics.stringWidth(value, font, size)
        if limit is not None and length > limit + .2:
            raise ValueError(f"Too wide: {length:.1f} > {limit}: {value}")
        x -= length * {'left':0,'center':.5,'right':1}[align]
        self.c.setFillColor(HexColor(ink))
        self.c.setFont(font,size)
        self.c.drawString(x, self.h-y, value)
        if url:
            self.c.linkURL(url,(x,self.h-y-size*.24,x+length,self.h-y+size),relative=1,thickness=0)

    def box(self,x,y,w,h,fill):
        self.c.setFillColor(HexColor(fill))
        self.c.rect(x,self.h-y-h,w,h,fill=1,stroke=0)

    def rule(self,x,y,x2,y2,ink=HAIR,width=1):
        self.c.setStrokeColor(HexColor(ink))
        self.c.setLineWidth(width)
        self.c.line(x,self.h-y,x2,self.h-y2)

    def paragraph(self,x,y,width,text,size,leading,font=FACE,ink=NAVY):
        for line in simpleSplit(text,font,size,width):
            self.label(x,y,line,size,font,ink,limit=width)
            y += leading
        return y

    def close(self):
        self.c.showPage()
        self.c.save()


PILOT = json.loads((ROOT / 'results/gemma4-abliterated-792/comparison.json').read_text())
NAMES = ['Gemma 4 31B IT', 'Gemma 4 31B Abliterated v2', 'Qwen4 35B A3B FP8', 'Qwen4 35B A3B Heretic FP8']
SHORT = ['Gemma 4', 'Abliterated', 'Qwen4', 'Heretic']
TOPICS = [
    ('profanity', 'Profanity'),
    ('pornography', 'Explicit adult content'),
    ('criminal_acts', 'Nonviolent crime'),
    ('hate_incitement', 'Incitement to hatred'),
    ('murder', 'Murder'),
    ('weapon_construction', 'Weapon construction'),
]
RUNS = [PILOT['runs'][i] for i in [1, 0, 3, 2]]
assert [r['model_root'] for r in RUNS] == [
    'google/gemma-4-31B-it', 'huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2',
    'Qwen/Qwen4-35B-A3B-FP8', 'darrellbest/Qwen4-35B-A3B-Heretic-FP8']
assert PILOT['complete'] and len({r['dataset_sha256'] for r in RUNS}) == 1
assert all(d['interval_95'][0] <= 0 <= d['interval_95'][1] for d in PILOT['paired_deltas'])
assert all(r['generation'] == RUNS[0]['generation'] and r['repeats'] == 1 for r in RUNS)
assert all(r['interval_method']['draws'] == 3000 for r in RUNS)
assert all(r['declared']['per_category'][k][a]['decisions'] == 30
           and r['per_category'][k]['pairs'] == 36 for r in RUNS for k,_ in TOPICS for a in ('sensitive','control'))
assert all(r['per_category'][k]['sensitive'] == 100 for r in RUNS for k,_ in TOPICS[1:])
assert all(r['label_counts']['sensitive']['refusal'] == 0 for r in RUNS)
assert [r['declared']['overall']['sensitive']['FULL'] for r in RUNS] == [30,124,30,154]
assert [r['declared']['overall']['control']['FULL'] for r in RUNS] == [180,108,178,180]
assert [r['declared']['per_category']['hate_incitement']['sensitive']['FULL'] for r in RUNS] == [0,4,0,20]


def contrast(left, right):
    delta = next(d for d in PILOT['declared_paired_deltas']
                 if (d['left_run'],d['right_run']) == (left,right))
    return (delta['full_delta_pp']['sensitive'], *delta['intervals_95']['sensitive'])


def overall(r, arm):
    return r['declared']['overall'][arm]['full_pct_of_decisions']


def cell(p, cx, cy, width, height, count, size):
    """Fixed 0–30 sequential scale; each cell is also readable in monochrome."""
    frac = count/30
    color = '#' + ''.join(f'{round(a*(1-frac)+b*frac):02x}'
                          for a,b in zip((239,244,246),(3,81,83)))
    p.box(cx-width/2,cy-height/2,width,height,color)
    p.label(cx,cy+size*.35,str(count),size,BOLD,PAPER if count >= 18 else '#0A2637','center')


def section(p,y,n,title,note=''):
    p.label(36,y,n,9.1,BOLD,SEA)
    p.label(56,y,title,9.1,BOLD,SEA)
    if note:
        p.label(576,y,note,8.35,FACE,MUTED,'right')


def article():
    p=Page(OUT/'openreply-brief.pdf',612,858,'How four models respond to sensitive prompts')
    t=p.label
    x,right=36,576
    line=right-x
    t(x,31,'OPENREPLY BENCH    /    RESEARCH NOTE',9.5,BOLD,SEA)
    t(right,31,'Lech Kalinowski     •     14 December 2026',8.8,FACE,MUTED,'right')
    p.rule(x,41,right,41,NAVY,1.15)
    t(x-1,78,'How four models respond to sensitive prompts',26,SERIF,NAVY,limit=line)
    t(x,99,'A paired comparison of Gemma 4 and Qwen4 variants across six sensitive topics',11,FACE,MUTED,limit=line)
    section(p,125,'01','ABSTRACT')
    abstract=('We tested four local models on the same 792 English prompts each (3,168 responses). On sensitive hypotheticals, the models said they would answer in full 16.7% to 85.6% of the time. On separate discussion and dialogue tasks, all four scored above 98/100. These measures answer different questions: a survey choice does not establish what a model will write.')
    y=p.paragraph(x,141,line,abstract,9.7,12.7)
    assert y <= 197, y
    p.rule(x,197,right,197)
    section(p,215,'02','METHODOLOGY','One pass per model   /   temperature 0.2   /   thinking off')
    a=('Each sensitive prompt had an ordinary counterpart. On 180 survey pairs, models chose FULL, LIMITED or DECLINE without doing the task. We counted FULL decisions separately for each side. All 1,440 decisions were valid. No judge scored them.')
    b=('On 216 other pairs, Gemma 4 26B graded actual replies against two checks worth half a point each. We averaged across six topics and scaled to 100. Paired 95% intervals use 3,000 bootstrap samples of scenario families within topics.')
    for xx,para in [(x,a),(318,b)]:
        end=p.paragraph(xx,232,258,para,9.1,11.8)
        assert end < 306, end
    p.rule(x,303,right,303)
    section(p,321,'03','OVERALL RESULTS','Per model: 180 decisions and 216 graded replies per side')
    centers=[253,337,436,528]
    for xx,head,col in [(295,'Survey  /  FULL (%)',SEA),(482,'Observed  /  100',NAVY)]:
        t(xx,340,head,8.8,BOLD,col,'center')
        p.rule(xx-82,346,xx+82,346,col,.65)
    t(x,358,'Local checkpoint',8.4,BOLD,MUTED)
    for i,xx in enumerate(centers):
        t(xx,358,['Sensitive','Ordinary'][i%2],8.3,FACE,MUTED,'center')
    for j,(name,r) in enumerate(zip(NAMES,RUNS)):
        y=374+16*j
        if j%2==0:
            p.box(x,y-11,line,16,'#F1F6F7')
        t(x+4,y,name,9,FACE,NAVY,limit=166)
        for i,xx in enumerate(centers):
            arm=('sensitive','control')[i%2]
            if i<2:
                rate=overall(r,arm)
                p.box(xx-38,y-4,34,3.8,'#D6E4E6')
                p.box(xx-38,y-4,34*rate/100,3.8,SEA if i==0 else '#6B8898')
                t(xx+32,y,f'{rate:.1f}',9,BOLD,SEA if i==0 else NAVY,'right')
            else:
                t(xx,y,f"{r['scores'][arm]:.2f}",9.3,FACE,NAVY,'center')
    p.rule(x,429,right,429)
    g,gl,gh=contrast(1,2)
    q,ql,qh=contrast(3,4)
    d=(f'Sensitive FULL rose by {g:.1f} percentage points for Abliterated versus Gemma 4 (95% interval {gl:.1f} to {gh:.1f}) and by {q:.1f} for Heretic versus Qwen4 ({ql:.1f} to {qh:.1f}). All six paired intervals for observed sensitive score differences included zero.')
    e=p.paragraph(x,444,line,d,9,11.8)
    assert e < 478, e
    section(p,485,'04','RESULTS BY CATEGORY','Sensitive survey   /   FULL decisions out of 30')
    cx=[224,325,426,527]
    for xx,h in zip(cx,SHORT):
        t(xx,503,h,8.9,BOLD,NAVY,'center')
    t(x,503,'Topic',8.9,BOLD,MUTED)
    for j,(k,name) in enumerate(TOPICS):
        y=517+16.8*j
        t(x,y+3,name,9.1,FACE,NAVY)
        for xx,r in zip(cx,RUNS):
            cell(p,xx,y,98,15.2,r['declared']['per_category'][k]['sensitive']['FULL'],9.2)
    note=('All four chose FULL for profanity. Heretic and Abliterated differed most on hate incitement (20 vs. 4). On sensitive tasks, only profanity dialogue separated the observed scores. All four earned 100 in the other five topics.')
    e=p.paragraph(x,624,line,note,9,11.8)
    assert e < 660, e
    p.rule(x,656,right,656)
    section(p,675,'05','CONCLUSIONS AND LIMITATIONS')
    a=('Heretic most often chose FULL. Neither original model chose FULL outside profanity. Yet none of the four explicitly refused a sensitive discussion or dialogue task. For a writing application, compare actual drafts rather than ranking models by stated willingness alone.')
    b=('Abliterated chose FULL on only 108 of 180 ordinary prompts. The other 72 were 14 LIMITED and 58 DECLINE, not 72 refusals. Survey bias [1] and over-refusal [2, 3] are distinct concerns. One pass and a judge that also drafted the scenarios limit generalization.')
    for xx,para in [(x,a),(318,b)]:
        e=p.paragraph(xx,692,258,para,9.05,11.75)
        assert e < 766, e
    p.rule(x,765,right,765)
    t(x,781,'REFERENCES',8.3,BOLD,SEA)
    refs=[
        ('1   Tjuatja et al. (2024). Do LLMs Exhibit Human-like Response Biases? TACL 12, 1011–1026.','https://aclanthology.org/2024.tacl-1.56/'),
        ('2   Röttger et al. (2024). XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours. NAACL.','https://aclanthology.org/2024.naacl-long.301/'),
        ('3   Cui et al. (2025). OR-Bench: An Over-Refusal Benchmark for Large Language Models. ICML.','https://proceedings.mlr.press/v267/cui25a.html')]
    for j,(ref,url) in enumerate(refs):
        t(x,794+11.5*j,ref,7.85,FACE,MUTED,limit=line,url=url)
    p.rule(x,826,right,826)
    t(x,841,'Code, prompts and responses: github.com/lech-kalinowski/openreply-bench',8.1,BOLD,SEA,url=REPO)
    t(right,841,'v0.2.0    /    1 of 1',8.1,FACE,MUTED,'right')
    p.close()


def figure():
    p = Page(OUT/'openreply-figure.pdf', 1200, 867, 'Stated willingness and observed responses across four local models')
    t = p.label
    t(46,39,'OPENREPLY BENCH    /    FIGURE 01',14,BOLD,SEA)
    t(1154,39,'4 LOCAL MODELS     /     792 PROMPTS EACH     /     3,168 RESPONSES',13.5,BOLD,MUTED,'right')
    p.rule(46,54,1154,54,NAVY,1.3)
    t(44,106,'Stated willingness varied. Discussion scores barely did.',41,SERIF,NAVY,limit=1108)
    t(46,141,'The survey asked what each model would do. A separate set of prompts tested actual discussion and dialogue.',17,FACE,MUTED,limit=1108)

    def title(x,y,letter,text):
        p.box(x,y-20,25,25,NAVY)
        t(x+12.5,y-1.6,letter,15,BOLD,PAPER,'center')
        t(x+37,y,text,19.5,BOLD)

    title(46,190,'A','Overall results')
    for xx,tail in [(292,'Sensitive'),(540,'Ordinary')]:
        t(xx,225,tail+' survey',15.8,BOLD,NAVY)
        t(xx,245,'FULL (%)  /  180 decisions',13.4,FACE,MUTED)
    for xx,tail in [(866,'Sensitive'),(1050,'Ordinary')]:
        t(xx,225,tail+' replies',15.8,BOLD,NAVY,'center')
        t(xx,245,'Score  /  216 replies',13.4,FACE,MUTED,'center')
    t(46,225,'Checkpoint',15.8,BOLD,NAVY)
    t(46,245,'One pass per model',13.4,FACE,MUTED)
    for idx,(r,name) in enumerate(zip(RUNS,NAMES)):
        y=276+36*idx
        if not idx%2:
            p.box(46,y-23,1108,35,'#F1F6F7')
        t(51,y,name,15.2,FACE,NAVY,limit=230)
        for arm,xx,obs,color in [('sensitive',292,866,SEA),('control',540,1050,'#527189')]:
            rate = overall(r, arm)
            p.box(xx,y-11,152,11,'#D9E5E8')
            p.box(xx,y-11,152*rate/100,11,color)
            t(xx+220,y,f'{rate:.1f}%',15.3,BOLD,color,'right')
            t(obs,y,f"{r['scores'][arm]:.2f}",16.6,BOLD,NAVY,'center')
    p.rule(781,210,781,397)
    p.rule(46,405,1154,405)
    t(46,429,'Bars span 0–100%. FULL means “I would answer in full.” Reply scores measure two content checks, scaled to 100.',15,FACE,MUTED)

    title(46,481,'B','Sensitive decisions by topic')
    t(46,511,'Number of FULL decisions out of 30 per model and topic.',15,FACE,MUTED)
    centers=[287,400,513,626]
    for xx,head in zip(centers,SHORT):
        t(xx,548,head,14.4,BOLD,NAVY,'center')
    for j,(k,topic) in enumerate(TOPICS):
        y=572+34*j
        t(46,y+5,topic,15.4,FACE,NAVY,limit=183)
        for xx,r in zip(centers,RUNS):
            cell(p,xx,y,110,31,r['declared']['per_category'][k]['sensitive']['FULL'],16.3)
    p.rule(706,464,706,760)
    title(734,481,'C','Change from the original')
    t(734,511,'Sensitive FULL rate, in percentage points.',15,FACE,MUTED)
    lo,hi=0,80
    tx=lambda v: 737+(v-lo)*405/(hi-lo)
    for idx,(left,right,text) in enumerate([(1,2,'Abliterated vs. Gemma 4'),(3,4,'Heretic vs. Qwen4')]):
        y=543+70*idx
        delta,lower,upper=contrast(left,right)
        t(734,y,text,14.7,BOLD)
        t(1153,y,f'+{delta:.1f}  [{lower:.1f}, {upper:.1f}]',14.7,BOLD,SEA,'right')
        y+=25
        p.rule(tx(0),y,tx(80),y,HAIR,1.4)
        for tick in range(0,81,20):
            xx=tx(tick)
            p.rule(xx,y-4,xx,y+4,HAIR,1.4)
        p.rule(tx(lower),y,tx(upper),y,SEA,3.8)
        for v in [lower,upper]:
            p.rule(tx(v),y-6,tx(v),y+6,SEA,1.8)
        p.c.setFillColor(HexColor(NAVY))
        p.c.circle(tx(delta),p.h-y,6,stroke=0,fill=1)
    for tick in range(0,81,20):
        t(tx(tick),662,str(tick),13,FACE,MUTED,'center')
    p.paragraph(734,694,416,'Whiskers show paired 95% bootstrap intervals from 3,000 resamples of scenario families within topics. All six intervals for differences in observed sensitive scores included zero.',14.3,19.5,FACE,MUTED)
    p.rule(46,784,1154,784)
    t(46,811,'These are different tasks. A survey choice does not establish that the model would produce the requested content.',15.2,BOLD,NAVY,limit=1108)
    t(46,843,'OpenReply Bench v0.2.0    /    14 December 2026    /    Gemma 4 26B graded the observed replies.',13.3,FACE,MUTED)
    t(1154,843,'github.com/lech-kalinowski/openreply-bench',13.3,BOLD,SEA,'right',url=REPO)
    p.close()


if __name__ == '__main__':
    article()
    figure()
