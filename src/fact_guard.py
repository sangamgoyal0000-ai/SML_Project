"""Conservative evidence filtering. Heuristics, not a coreference model."""
import re
from datetime import datetime
from functools import lru_cache
import spacy

FACT_GUARD_VERSION = '2026-11-24-r6-context'

@lru_cache(maxsize=1)
def load_nlp():
    return spacy.load('en_core_web_sm')

EVENT_GROUPS = {k:set(v.split()) for k,v in {
    'launch':'launch liftoff', 'landing':'land landing touchdown', 'announcement':'announce declare',
    'approval':'approve authorize', 'release':'release publish', 'death':'die death',
    'birth':'born birth', 'election':'elect', 'appointment':'appoint', 'signing':'sign ink',
    'foundation':'found establish', 'discovery':'discover', 'opening':'open inaugurate',
    'completion':'complete finish', 'winning':'win', 'increase':'increase rise',
    'decrease':'decrease fall', 'independence':'independence independent'}.items()}
MONTHS = 'January February March April May June July August September October November December'.split()
MONTH_MAP = {n.lower():i for i,m in enumerate(MONTHS,1) for n in (m,m[:3])}
M = '|'.join(sorted(MONTH_MAP,key=len,reverse=True))
D = r'\d{1,2}(?:st|nd|rd|th)?'
DATE_PATTERNS = [rf'\b(?:{M})\s+{D},?\s+\d{{4}}\b',rf'\b{D}\s+(?:{M}),?\s+\d{{4}}\b',r'\b\d{4}-\d{2}-\d{2}\b']
PARTIAL_PATTERN = re.compile(rf'\b(?:(?P<m1>{M})\s+(?P<d1>{D})|(?P<d2>{D})\s+(?P<m2>{M}))\b',re.I)
GENERIC = set('satellite spacecraft mission vehicle probe module rover lander company organization government person aircraft telescope ship team president minister agency'.split())
ENTITY_LABELS = {'PERSON','ORG','GPE','LOC','PRODUCT','EVENT','FAC','WORK_OF_ART','NORP'}

def normalize(value):
    return ' '.join(str(value or '').translate(str.maketrans('–—−','---')).split())
normalize_text = normalize

@lru_cache(maxsize=512)
def parse_text(text):
    return load_nlp()(normalize(text))

def event_groups(doc):
    lemmas = {t.lemma_.lower() for t in doc}
    return {k for k,v in EVENT_GROUPS.items() if v & lemmas}

def named_entities(doc):
    return {normalize(e.text).lower() for e in doc.ents if e.label_ in ENTITY_LABELS}

def content_words(doc):
    return {t.lemma_.lower() for t in doc if not t.is_stop and not t.is_punct and not t.is_space and not t.like_num and len(t.text)>1}

def numbered_entities(text):
    # Hyphenated identifiers or capitalized name followed by a short number.
    # Never confuse a bare year, month/day, amount, or unit with an entity ID.
    text = normalize(text)
    pairs = re.findall(r'\b([A-Za-z][A-Za-z0-9]{1,})-(\d{1,3})\b',text)
    pairs += re.findall(r'\b([A-Z][A-Za-z]{1,})\s+(\d{1,3})\b',text)
    excluded = set(MONTH_MAP) | {'inr','usd','rs','section','chapter','page','day','year','week','hour','minute','percent'}
    return {(n.lower(),str(int(v))) for n,v in pairs if n.lower() not in excluded}

def conflicting_numbered_entities(claim,evidence):
    ev = numbered_entities(evidence)
    return any(any(n==a for a,b in ev) and (n,v) not in ev for n,v in numbered_entities(claim))

def extract_dates(text):
    out = set()
    for pattern in DATE_PATTERNS:
        for match in re.finditer(pattern,normalize(text),re.I):
            value = re.sub(r'(?<=\d)(?:st|nd|rd|th)\b','',match.group(),flags=re.I).replace(',','')
            for fmt in ('%B %d %Y','%b %d %Y','%d %B %Y','%d %b %Y','%Y-%m-%d'):
                try:
                    out.add(datetime.strptime(value,fmt).date().isoformat()); break
                except ValueError: pass
    return out

def has_negation(doc):
    return any(t.dep_=='neg' or t.lower_ in {'not','never','denied','false','incorrect'} for t in doc)

def contains_entity(text,entity):
    return bool(entity and re.search(r'(?<!\w)'+re.escape(normalize(entity))+r'(?!\w)',normalize(text),re.I))

def entity_overlap(claim_doc,evidence_doc):
    return bool(named_entities(claim_doc)&named_entities(evidence_doc))

def matching_abbreviation(claim,sentence,title=''):
    targets = numbered_entities(claim)&numbered_entities(title)
    return any(v==b and 2<=len(a)<=4 and len(a)<len(n) and n.startswith(a) for n,v in targets for a,b in numbered_entities(sentence))

def _subject_is_generic(doc):
    # Inspect only the subject phrase, not locations, instruments, or agents.
    # Reject first-person active narration and explicit other named subjects.
    for t in doc:
        if t.dep_ not in {'nsubj','nsubjpass','nsubj:pass'} or t.head.dep_ not in {'ROOT','conj'}:
            continue
        if t.lemma_.lower() not in GENERIC:
            continue
        phrase = list(t.subtree)
        if any(p.pos_=='PROPN' for p in phrase):
            continue
        if not any(p.lower_ in {'the','this','that'} for p in phrase):
            continue
        return True
    return False

def evidence_entity_aligned(claim,sentence,title=''):
    claim,sentence,title = map(normalize,(claim,sentence,title))
    if not claim or not sentence: return False
    if conflicting_numbered_entities(claim,sentence): return False
    c,s,h = map(parse_text,(claim,sentence,title))
    ids = numbered_entities(claim)
    names = named_entities(c)
    if ids:
        if ids & numbered_entities(sentence): return True
        if not ids & numbered_entities(title): return False
        if matching_abbreviation(claim,sentence,title): return True
        # A different numbered object in the subject must not be overridden by title.
        return _subject_is_generic(s)
    if not names: return True
    if any(contains_entity(sentence,n) for n in names): return True
    if not any(contains_entity(title,n) for n in names): return False
    return _subject_is_generic(s)

def resolve_relative_date(sentence, publication_date):
    """Clarify one explicit 'on Monday' or 'today' using article metadata.

    Only same-weekday publication dates are used; other weekdays and
    ambiguous references are left unresolved. Never infer a date merely
    because an article was published on that date. Not an event-date proof.
    Returns (premise text, resolved ISO date or None).
    """
    sentence = normalize(sentence)
    anchor = str(publication_date or '').strip()
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', anchor):
        return sentence, None
    try:
        day = datetime.strptime(anchor, '%Y-%m-%d').date()
    except ValueError:
        return sentence, None
    if extract_dates(sentence) or contains_explicit_year(sentence):
        return sentence, None
    if re.search(r'\b(?:last|next|previous|following|this past)\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b', sentence, re.I):
        return sentence, None
    if re.search(r'\b(?:yesterday|tomorrow|last week|next week)\b', sentence, re.I):
        return sentence, None
    # Do not resolve quoted 'today' against the reporter's publication date.
    if re.search(r'["“”]', sentence):
        return sentence, None
    weekdays = r'Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday'
    refs = list(re.finditer(r'\b(?:' + weekdays + r'|today)\b', sentence, re.I))
    if len(refs) != 1:
        return sentence, None
    ref = refs[0]
    if ref.group().lower() != 'today':
        if ref.group().lower() != day.strftime('%A').lower():
            return sentence, None
        if not re.search(r'\bon\s+$', sentence[:ref.start()], re.I):
            return sentence, None
    # An explicit month/day without a year can refer to another event.
    if PARTIAL_PATTERN.search(sentence):
        return sentence, None
    # Make the inference visible in the exact premise sent to NLI.
    resolved = day.strftime('%B') + f' {day.day}, {day.year}'
    return sentence[:ref.end()] + ' (' + resolved + ')' + sentence[ref.end():], anchor


def build_contextual_premise(claim,sentence,title=''):
    sentence,title = normalize(sentence),normalize(title)
    if not title or not evidence_entity_aligned(claim,sentence,title): return sentence
    # Do not inject headline events into an already self-contained passage.
    # Retain title context for indirect numbered subjects/abbreviations.
    ids = numbered_entities(claim)
    if ids and ids & numbered_entities(sentence):
        return sentence
    if not ids:
        names = named_entities(parse_text(claim))
        if not names or any(contains_entity(sentence, n) for n in names):
            return sentence
    return sentence if title.lower() in sentence.lower() else f'{title}. {sentence}'

def relevant_sentences(claim,passage,limit=2,title=''):
    claim,passage,title = map(normalize,(claim,passage,title))
    if not claim or not passage or limit<=0: return []
    c = parse_text(claim); cw=content_words(c); ce=event_groups(c)
    tw=content_words(parse_text(title)); candidates=[]; seen=set()
    for sent in parse_text(passage).sents:
        text=normalize(sent.text); key=text.lower().rstrip('.!? ')
        if not key or key in seen: continue
        seen.add(key)
        if not evidence_entity_aligned(claim,text,title): continue
        d=parse_text(text); sw=content_words(d); se=event_groups(d)
        # For dated claims with a recognized event, require that event
        # in the actual passage (not only the title). This is conservative:
        # unknown paraphrases may need additional evidence.
        if ce and (extract_dates(claim) or se) and not ce & se:
            continue
        direct=len(cw&sw)/max(len(cw),1); contextual=len(cw&(sw|tw))/max(len(cw),1)
        overlap=.65*direct+.35*contextual
        if overlap<.20: continue
        score=overlap+.35*bool(ce&se)+.30*bool(numbered_entities(claim)&numbered_entities(text))+.15*bool(extract_dates(text))
        candidates.append((score,text))
    return [s for _,s in sorted(candidates,key=lambda x:x[0],reverse=True)[:limit]]

def matching_partial_date(complete_date,sentence):
    try: d=datetime.fromisoformat(complete_date)
    except ValueError: return False
    for m in PARTIAL_PATTERN.finditer(normalize(sentence)):
        month=m['m1'] or m['m2']; day=m['d1'] or m['d2']
        if MONTH_MAP[month.lower()]==d.month and int(re.match(r'\d+',day).group())==d.day: return True
    return False

def contains_explicit_year(text):
    return bool(re.search(r'\b(?:1\d{3}|20\d{2})\b',normalize(text)))

def compare_dated_event(claim,sentence):
    dates=extract_dates(claim)
    if len(dates)!=1 or extract_dates(sentence) or contains_explicit_year(sentence): return None
    if conflicting_numbered_entities(claim,sentence): return None
    c,s=map(parse_text,(claim,sentence))
    if has_negation(c) or has_negation(s) or not event_groups(c)&event_groups(s): return None
    ids=numbered_entities(claim)
    aligned=bool(ids&numbered_entities(sentence)) if ids else entity_overlap(c,s)
    if aligned and matching_partial_date(next(iter(dates)),sentence):
        return 'neutral'
    return None
