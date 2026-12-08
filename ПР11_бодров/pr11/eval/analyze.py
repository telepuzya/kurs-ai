import argparse
import datetime
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ATTEMPT = "llm.attempt"
CACHE = "llm.cache"


def load(path: Path, since: str | None = None) -> list[dict]:
    records: list[dict] = []
    broken = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                broken += 1
                continue
            if since and str(record.get("ts", "")) < since:
                continue
            records.append(record)
    if broken:
        print(f"(пропущено рядків, що не розбираються: {broken})", file=sys.stderr)
    return records


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def group(records: list[dict], key: str) -> dict:
    groups: dict = defaultdict(list)
    for record in records:
        groups[record.get(key)].append(record)
    return groups


def _ts(record: dict) -> datetime.datetime | None:
    try:
        return datetime.datetime.fromisoformat(str(record.get("ts", "")))
    except ValueError:
        return None


def _fmt(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _events(records: list[dict], name: str) -> list[dict]:
    return [r for r in records if r.get("event") == name]


def summary(records: list[dict]) -> None:
    if not records:
        print("записів немає")
        return
    stamps = [str(r.get("ts", "")) for r in records]
    print(f"записів: {len(records)}; від {min(stamps)} до {max(stamps)}")
    print("рівні:", dict(Counter(r.get("level") for r in records)))
    print("події:")
    for event, count in Counter(r.get("event") for r in records).most_common():
        print(f"  {count:>6}  {event}")


def slow(records: list[dict]) -> None:
    attempts = [r for r in _events(records, ATTEMPT) if isinstance(r.get("duration_ms"), (int, float))]
    if not attempts:
        print("звертань до провайдера в журналі немає")
        return
    durations = [float(r["duration_ms"]) for r in attempts]
    firsts = [float(r["first_token_ms"]) for r in attempts if isinstance(r.get("first_token_ms"), (int, float))]
    queues = [float(r["queue_ms"]) for r in attempts if isinstance(r.get("queue_ms"), (int, float))]
    p50, p95 = percentile(durations, 0.5), percentile(durations, 0.95)
    print(f"звертань: {len(attempts)}; тривалість, мс: медіана {_fmt(p50, 0)}, p95 {_fmt(p95, 0)}, "
          f"максимум {_fmt(max(durations), 0)} (середнє {_fmt(sum(durations) / len(durations), 0)} — "
          "не для оцінки «повільно»)")
    print(f"до першого фрагмента, мс: медіана {_fmt(percentile(firsts, 0.5), 0)}, p95 {_fmt(percentile(firsts, 0.95), 0)}")
    print(f"у черзі шлюзу, мс: медіана {_fmt(percentile(queues, 0.5), 0)}, p95 {_fmt(percentile(queues, 0.95), 0)}")
    threshold = (p50 or 0) * 2
    slow_ones = [r for r in attempts if float(r["duration_ms"]) > threshold]
    print(f"«повільно» тут — понад 2 × медіани = {_fmt(threshold, 0)} мс: {len(slow_ones)} звертань "
          f"({len(slow_ones) * 100 // len(attempts)} %)")
    print("\nдесять найдовших:")
    print(f"  {'час':<26} {'чернетка':<9} {'спр.':>4} {'провайдер':<9} {'статус':<8} {'разом':>7} "
          f"{'черга':>6} {'1-й фр.':>8} {'генерація':>10}")
    for r in sorted(attempts, key=lambda r: -float(r["duration_ms"]))[:10]:
        first = r.get("first_token_ms")
        generation = None if first is None else float(r["duration_ms"]) - float(first)
        print(f"  {str(r.get('ts', ''))[:26]:<26} {str(r.get('draft_id', '')):<9} {str(r.get('attempt', '')):>4} "
              f"{str(r.get('provider', '')):<9} {str(r.get('status', '')):<8} {_fmt(float(r['duration_ms']), 0):>7} "
              f"{_fmt(r.get('queue_ms'), 0):>6} {_fmt(first, 0):>8} {_fmt(generation, 0):>10}")
    print("\nза провайдером:")
    for name, rows in sorted(group(attempts, "provider").items(), key=lambda kv: str(kv[0])):
        d = [float(r["duration_ms"]) for r in rows]
        print(f"  {name}: звертань {len(rows)}, медіана {_fmt(percentile(d, 0.5), 0)} мс, "
              f"p95 {_fmt(percentile(d, 0.95), 0)} мс")
    print("\nза годиною (UTC):")
    hours: dict = defaultdict(list)
    for r in attempts:
        stamp = _ts(r)
        if stamp is not None:
            hours[stamp.strftime("%H:00")].append(float(r["duration_ms"]))
    for hour in sorted(hours):
        d = hours[hour]
        print(f"  {hour}  звертань {len(d):>4}, медіана {_fmt(percentile(d, 0.5), 0)} мс, "
              f"p95 {_fmt(percentile(d, 0.95), 0)} мс")


def failed(records: list[dict]) -> None:
    attempts = _events(records, ATTEMPT)
    errors = [r for r in attempts if r.get("status") == "error"]
    print(f"звертань: {len(attempts)}; невдалих: {len(errors)}")
    print("невдалі за видом збою:")
    for kind, count in Counter(r.get("kind") for r in errors).most_common():
        retry = sum(1 for r in errors if r.get("kind") == kind and r.get("retryable"))
        print(f"  {count:>5}  {kind}  (можна повторити: {retry})")
    failed_drafts = _events(records, "draft.failed")
    print(f"остаточних збоїв чернеток: {len(failed_drafts)}; за видом: "
          f"{dict(Counter(r.get('kind') for r in failed_drafts))}")
    by_draft: dict = defaultdict(list)
    for r in attempts:
        if r.get("draft_id"):
            by_draft[r["draft_id"]].append(r)
    done_ids = {r.get("draft_id") for r in _events(records, "draft.done")}
    first_failed = [d for d, rows in by_draft.items()
                    if any(r.get("attempt") == 1 and r.get("status") == "error" for r in rows)]
    recovered = [d for d in first_failed if d in done_ids]
    share = len(recovered) * 100 // len(first_failed) if first_failed else 0
    print(f"чернеток із невдалою першою спробою: {len(first_failed)}; з них завершилися успіхом: "
          f"{len(recovered)} ({share} %) — саме стільки чернеток урятувалі повтори")
    cost_failed = sum(float(r.get("cost") or 0) for r in errors)
    cost_all = sum(float(r.get("cost") or 0) for r in attempts)
    print(f"вартість звертань, що завершилися збоєм: {cost_failed:.6f} $ "
          f"({cost_failed * 100 / cost_all if cost_all else 0:.1f} % вартості спроб)")
    fallbacks = _events(records, "llm.fallback")
    print(f"запасних варіантів: {len(fallbacks)}")


def repeated(records: list[dict]) -> None:
    cache_events = _events(records, CACHE)
    keys: dict = defaultdict(list)
    for r in cache_events:
        if r.get("key"):
            keys[r["key"]].append(r)
    repeated_keys = {k: v for k, v in keys.items() if len(v) >= 2}
    print(f"ключів кешу: {len(keys)}; повторюваних: {len(repeated_keys)}")
    for key, rows in sorted(repeated_keys.items(), key=lambda kv: -len(kv[1]))[:10]:
        kinds = dict(Counter(r.get("cache") for r in rows))
        print(f"  {key}  подій {len(rows)}  {kinds}  зразок {rows[0].get('sample', '')}")
    drafts = _events(records, "draft.created")
    per_sample = Counter(r.get("sample") for r in drafts)
    print("\nчернеток за зразком (найчастіші):")
    for sample, count in per_sample.most_common(5):
        print(f"  {sample}: {count}")
    attempts = _events(records, ATTEMPT)
    per_draft = Counter(r.get("draft_id") for r in attempts if r.get("draft_id"))
    multi = {d: c for d, c in per_draft.items() if c > 1}
    print(f"\nчернеток з кількома спробами: {len(multi)}")
    for draft_id, count in sorted(multi.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  {draft_id}: спроб {count}")
    client_times: dict = defaultdict(list)
    for r in drafts:
        stamp = _ts(r)
        if stamp is not None:
            client_times[r.get("client")].append(stamp)
    bursts = []
    for client, times in client_times.items():
        times.sort()
        best = max((sum(1 for u in times if 0 <= (t - u).total_seconds() < 60) for t in times), default=0)
        if best >= 5:
            bursts.append((client, best))
    print(f"клієнтів із серією 5+ замовлень за хвилину: {len(bursts)}")
    for client, best in sorted(bursts, key=lambda kv: -kv[1])[:5]:
        print(f"  {client}: до {best} за хвилину")


def spend(records: list[dict]) -> None:
    attempts = _events(records, ATTEMPT)
    total = sum(float(r.get("cost") or 0) for r in attempts)
    estimated = sum(1 for r in attempts if r.get("cost_estimated"))
    print(f"вартість звертань разом: {total:.6f} $; звертань: {len(attempts)}; з оцінкою (без точного usage): {estimated}")
    print("\nза днем:")
    days: dict = defaultdict(float)
    for r in attempts:
        days[str(r.get("ts", ""))[:10]] += float(r.get("cost") or 0)
    for day in sorted(days):
        print(f"  {day}  {days[day]:.6f} $")
    print("\nза моделлю:")
    models: dict = defaultdict(lambda: [0, 0.0, 0, 0])
    for r in attempts:
        row = models[r.get("model")]
        row[0] += 1
        row[1] += float(r.get("cost") or 0)
        row[2] += int(r.get("prompt_tokens") or 0)
        row[3] += int(r.get("completion_tokens") or 0)
    for model, (count, cost, tin, tout) in models.items():
        print(f"  {model}: звертань {count}, токенів вхід {tin}, вихід {tout}, {cost:.6f} $")
    done = _events(records, "draft.done")
    costs = [float(r["cost"]) for r in done if isinstance(r.get("cost"), (int, float))]
    if costs:
        print(f"\nчернеток завершено: {len(done)}; середня вартість чернетки: {sum(costs) / len(costs):.6f} $; "
              f"найдорожча: {max(costs):.6f} $")
    client_of = {r.get("draft_id"): r.get("client") for r in _events(records, "draft.created")}
    per_client: dict = defaultdict(float)
    for r in done:
        per_client[client_of.get(r.get("draft_id"), "?")] += float(r.get("cost") or 0)
    print("\nза клієнтом:")
    for client, cost in sorted(per_client.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {client}: {cost:.6f} $")
    failed_cost = sum(float(r.get("cost") or 0) for r in attempts if r.get("status") == "error")
    print(f"\nвартість спроб, що завершилися збоєм: {failed_cost:.6f} $ — заплачено ні за що")
    warns = _events(records, "budget.warning")
    exceeded = _events(records, "budget.exceeded")
    print(f"події бюджету: попередження {len(warns)}, відмова {len(exceeded)}")


def cache_report(records: list[dict]) -> None:
    events = _events(records, CACHE)
    counts = Counter(r.get("cache") for r in events)
    hits, shared, misses, bypass = counts.get("hit", 0), counts.get("shared", 0), counts.get("miss", 0), counts.get("bypass", 0)
    looked = hits + shared + misses
    share = (hits + shared) * 100 / looked if looked else 0
    print(f"влучань: {hits}; спільних у польоті: {shared}; промахів: {misses}; обійдено (fresh): {bypass}")
    print(f"частка влучань серед звернень до кешу: {share:.1f} %")
    saved_cost = sum(float(r.get("saved_cost") or 0) for r in events if r.get("cache") in ("hit", "shared"))
    attempts = _events(records, ATTEMPT)
    spent = sum(float(r.get("cost") or 0) for r in attempts)
    print(f"заощаджено звертань до провайдера: {hits + shared}; заощаджено грошей (за ціною першої генерації): "
          f"{saved_cost:.6f} $; витрачено на звертання: {spent:.6f} $")
    per_sample: dict = defaultdict(lambda: [0, 0])
    for r in events:
        if r.get("cache") in ("hit", "shared"):
            per_sample[r.get("sample")][0] += 1
        if r.get("cache") in ("hit", "shared", "miss"):
            per_sample[r.get("sample")][1] += 1
    print("\nзвернення, що найчастіше брали з кешу:")
    for sample, (served, total) in sorted(per_sample.items(), key=lambda kv: -kv[1][0])[:8]:
        print(f"  {sample}: з кешу {served} із {total}")


SECTIONS = {
    "summary": summary,
    "slow": slow,
    "failed": failed,
    "repeated": repeated,
    "spend": spend,
    "cache": cache_report,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Аналіз журналу JSON lines застосунку ПР11.")
    parser.add_argument("log", nargs="?", default="logs/app.jsonl")
    parser.add_argument("--since", help="брати записи від цієї дати/часу (ISO), наприклад 2026-10-23")
    parser.add_argument("--section", choices=["all", *SECTIONS], default="all")
    args = parser.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"журналу немає: {path}", file=sys.stderr)
        return 1
    records = load(path, args.since)
    names = list(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        print(f"\n=== {name}")
        SECTIONS[name](records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
