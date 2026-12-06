#!/usr/bin/env python3
"""FineTray loyalty message preview. Local input and output only; no delivery code."""
import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
DEMO_DATE = date(2026, 12, 4)  # A fictional Friday; reproducible on any day.
CHANNELS = ('push', 'whatsapp')
LABELS = {'feedback': 'Feedback request', 'food_nudge': 'Playful food nudge',
          'welcome_back': 'Welcome back', 'none': 'None'}
CONSENTS = ('promo_push', 'promo_whatsapp', 'feedback_push', 'feedback_whatsapp')
WEEKDAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')


def read_rows(path, columns):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(columns) <= set(reader.fieldnames or ()):
            raise ValueError(f'{path.name}: required columns: {", ".join(columns)}')
        return [{k: (row.get(k) or '').strip() for k in columns} for row in reader]


def load_data(folder):
    folder = Path(folder)
    people = read_rows(folder / 'customers.csv', ('customer_id', 'first_name', *CONSENTS,
                                                  'last_promo_date', 'last_feedback_date'))
    customers = {}
    for p in people:
        cid = p['customer_id']
        if not cid or cid in customers or not p['first_name']:
            raise ValueError(f'Missing name or missing/duplicate customer ID: {cid!r}')
        # Only an explicit yes opts a person in; blanks and other values fail closed.
        for col in CONSENTS:
            p[col] = p[col].lower() == 'yes'
        for col in ('last_promo_date', 'last_feedback_date'):
            p[col] = date.fromisoformat(p[col]) if p[col] else None
        customers[cid] = p
    orders = read_rows(folder / 'orders.csv', ('order_id', 'customer_id', 'order_date',
                                             'item', 'category', 'status'))
    seen, history = set(), defaultdict(list)
    for o in orders:
        oid, cid = o['order_id'], o['customer_id']
        if not oid or oid in seen or cid not in customers:
            raise ValueError(f'Missing/duplicate order or unknown customer in order {oid!r}')
        seen.add(oid)
        o['order_date'] = date.fromisoformat(o['order_date'])
        if o['status'].lower() == 'completed':
            if not o['item'] or not o['category']:
                raise ValueError(f'Completed order {oid!r} needs an item and category')
            history[cid].append(o)
    templates = json.loads((folder / 'templates.json').read_text(encoding='utf-8'))
    for kind in ('feedback', 'food_nudge', 'welcome_back'):
        for channel in CHANNELS:
            for key in ('title', 'body'):
                if not isinstance(templates[kind][channel][key], str):
                    raise ValueError(f'Missing template text: {kind}/{channel}/{key}')
    return customers, history, templates


@dataclass
class Preview:
    as_of: str
    customer_id: str
    customer: str
    channel: str
    status: str
    intent: str
    reason: str
    title: str = ''
    body: str = ''


def favourite(rows):
    counts = Counter(r['item'] for r in rows)
    # Rows are newest first: ties resolve to the most recently ordered item.
    return max((r['item'] for r in rows), key=counts.get)


def choose_intent(rows, today):
    if not rows:
        return 'none', '', 'No completed order on or before the preview date.'
    latest = rows[0]
    age = (today - latest['order_date']).days
    if age <= 2:
        when = ('today', 'yesterday', 'two days ago')[age]
        return 'feedback', latest['item'], f"Most recent completed order: {latest['item']}, {when}."
    days = sorted({o['order_date'] for o in rows})
    if len(days) >= 3:
        gap = median((b - a).days for a, b in zip(days, days[1:]))
        if age >= max(14, gap * 2):
            return ('welcome_back', favourite(rows),
                    f'{age} days since last visit; usual gap is {gap:g} days across {len(days)} visit dates.')
    # A single big order, or two orders on the same date, is not a weekly habit.
    weekly = [r for r in rows if (today - r['order_date']).days < 60
              and r['order_date'].weekday() == today.weekday()]
    visits = defaultdict(set)
    for r in weekly:
        visits[r['category']].add(r['order_date'])
    if visits:
        cat = max(visits, key=lambda c: len(visits[c]))
        n = len(visits[cat])
        if n >= 2:
            return ('food_nudge', favourite([r for r in weekly if r['category'] == cat]),
                    f'{cat.capitalize()} ordered on {n} different {WEEKDAYS[today.weekday()]}s in the last 60 days.')
    return 'none', '', 'No recent meal, overdue visit pattern, or repeated same-weekday food preference.'


def make_preview(person, history, templates, today, channel):
    if channel not in CHANNELS:
        raise ValueError('Channel must be push or whatsapp')
    rows = sorted((r for r in history if r['order_date'] <= today),
                  key=lambda r: (r['order_date'], r['order_id']), reverse=True)
    kind, item, reason = choose_intent(rows, today)
    result = Preview(today.isoformat(), person['customer_id'], person['first_name'],
                     channel, 'no_draft', kind, reason)
    if kind == 'none':
        return result
    purpose = 'feedback' if kind == 'feedback' else 'promo'
    if not person[f'{purpose}_{channel}']:
        result.reason = f'No explicit {purpose} opt-in for this channel.'
        return result
    last = person[f'last_{purpose}_date']
    if last and last > today:
        result.reason = 'Contact history is dated after the preview date; cannot verify the contact limit.'
        return result
    if last and purpose == 'feedback' and last >= rows[0]['order_date']:
        result.reason = 'Feedback was already requested on or after the latest completed order.'
        return result
    if last and (today - last).days < 7:
        result.reason = f'{purpose.capitalize()} contact limit: previous contact on {last.isoformat()}; wait at least 7 days.'
        return result
    fields = dict(name=person['first_name'], item=item, weekday=WEEKDAYS[today.weekday()])
    t = templates[kind][channel]
    result.status = 'draft'
    result.title, result.body = t['title'].format(**fields), t['body'].format(**fields)
    return result


def display(p):
    label = 'Push notification' if p.channel == 'push' else 'WhatsApp'
    head = f'{p.customer} ({p.customer_id}) | {label}'
    if p.status == 'no_draft':
        return f'{head} | NO DRAFT\n  Why: {p.reason}'
    title = f'  {p.title}\n' if p.title else ''
    return f'{head} | {LABELS[p.intent]}\n  Why: {p.reason}\n{title}  {p.body}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--as-of', type=date.fromisoformat, default=DEMO_DATE, metavar='YYYY-MM-DD')
    parser.add_argument('--customer', metavar='ID', help='Preview a single customer, e.g. C102')
    parser.add_argument('--channel', choices=[*CHANNELS, 'both'], default='push')
    parser.add_argument('--format', choices=['text', 'csv', 'json'], default='text')
    args = parser.parse_args()
    try:
        people, histories, templates = load_data(args.data_dir)
        if args.customer and args.customer not in people:
            parser.error('Unknown customer ID. Choose: ' + ', '.join(people))
        previews = [make_preview(p, histories[cid], templates, args.as_of, ch)
                    for cid, p in people.items() if not args.customer or cid == args.customer
                    for ch in (CHANNELS if args.channel == 'both' else [args.channel])]
        if args.format == 'json':
            print(json.dumps([asdict(p) for p in previews], ensure_ascii=False, indent=2))
        elif args.format == 'csv':
            out = csv.DictWriter(sys.stdout, fieldnames=Preview.__dataclass_fields__)
            out.writeheader()
            out.writerows(asdict(p) for p in previews)
        else:
            print(f'FineTray | Message preview | {args.as_of} | Fictional data · No delivery\n')
            print('\n\n'.join(display(p) for p in previews))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Preview error: {exc}\n')


if __name__ == '__main__':
    main()
