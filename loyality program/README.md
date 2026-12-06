# FineTray · Loyalty message preview

Give the demo fictional order histories and it answers: **What would be worth saying to this customer, and why?** It produces local drafts, not notifications. It has no send command, API key, network integration, chatbot, or contact details. Message wording comes from editable templates, not a trained model. All names, orders, and contact records are invented for a single restaurant.

## Start here

For a no-setup walkthrough, open `examples/meeting-preview.txt`. To run the demo, extract the whole ZIP, open a terminal in the directory containing `preview.py`, and run the following with Python 3.8+ (on Windows, replace `python3` with `py -3`). No packages need installing.

```bash
python3 preview.py
python3 preview.py --customer C102 --channel both
python3 preview.py --customer C107 --channel both
```

The default is a push preview as of **Friday, 4 December 2026**, not your device’s current date. It is intentionally fixed so that the same order histories always demonstrate the same scenarios. The reason is an internal review note, **not part of the customer message**. Push drafts have a title and body; WhatsApp drafts are plain chat text. Comparing both channels does not mean both should be used.

## A one-minute meeting demo

1. **Asha (C101):** Show her completed biryani order from the day before. Read the feedback draft. Point out that the restaurant asks about a specific dish instead of using a generic survey.
2. **Ravi (C102):** Run the second command above. His four Friday pizza orders lead to a playful food message; the same reason produces different wording for push and WhatsApp.
3. **Meera (C103):** Show the welcome-back draft. Her missed weekly pattern is the internal reason, but the message itself does not mention tracking her absence.
4. **Ishaan (C107):** Run the third command. The exact same customer and order history produce a WhatsApp draft but **no push draft**, because only WhatsApp promotions were opted into.

## How draft selection works

The following are illustrative demo decisions, not official FineTray policies. Only completed orders on or before the preview date count. Distinct visit dates, not the number of orders on one date, establish a repeated pattern. The first matching rule wins:

| Priority | Trigger | Result |
| --- | --- | --- |
| 1 | Latest completed order is today, yesterday, or two days ago | Ask about that item. |
| 2 | At least three distinct visit dates; absence is at least 14 days and at least twice the median gap between visit dates | Invite the customer back for their most frequently ordered item. |
| 3 | Same category ordered on at least two distinct occurrences of the preview weekday in the last 60 days | Suggest the most frequently ordered item from that weekday and category. |
| Otherwise | Too little history or no matching pattern | No draft. |

After selection, the demo checks purpose-specific and channel-specific permission. It allows at most one contact per purpose in seven days across channels, and does not ask for feedback twice for the latest meal. These checks use fictional previous-contact dates supplied in the data; **running a preview does not change them**. If blocked, no message text is returned and the demo does not try a different purpose to get around the restriction.

## Change or inspect the demo

- `data/customers.csv`: names, opt-in flags, and previous-contact dates. Only `yes` means opt-in. Blank dates mean no recorded prior contact.
- `data/orders.csv`: one row per fictional order, with one representative item/category. Cancelled orders do not count. A production integration would need verified order-line data and consent history.
- `data/templates.json`: six editable templates (three purposes × two channels). Keep placeholders `{name}`, `{item}`, and `{weekday}` where appropriate.
- `examples/all-previews.csv`: all channel decisions, including blocked drafts with the reason and empty message fields.

```bash
python3 preview.py --channel both --format csv > my-previews.csv
python3 preview.py --customer C102 --as-of 2026-12-05
python3 -m unittest discover -s tests -v
```

An alternate date changes which orders count, but does not reconstruct past permissions: consent flags are a fixed demo snapshot. There is no scheduling, menu availability lookup, offer assignment, or claim of predicted response. To change the restaurant voice, edit the templates and re-run the script.
