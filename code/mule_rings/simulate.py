"""A made-up bank network with money mule rings hidden among innocent lookalikes.

No real customer appears here. The aim is a fair test bed: many honest people also receive money from several others
and pass it on quickly, so a detector cannot win by spotting speed alone.

Honest behaviour          pay, rent, shopping, transfers between friends
Honest lookalikes         savings clubs, event organisers, students paying tuition, people collecting for relatives,
                          crypto traders, sellers of used goods, landlords, small shops
Rings                     victims pay mules, mules keep a cut and pass the rest on, someone cashes out

Three ring styles. A detector may train on the first two. The third is kept for testing only.
    fast      new accounts, money leaves within hours, one controller
    patient   older accounts with normal lives, money leaves over days in several parts
    layered   more victims paying less, two layers of mules, two controllers
"""
import numpy as np
import pandas as pd

DAYS = 90
CASH, EXCHANGE, BILLS = -1, -2, -3         # destinations outside the bank
GROUPS = ("person", "shop", "landlord", "employer")


def network(seed, styles=("fast", "patient"), people=7300, rings=10):
    rng = np.random.default_rng(seed)
    size = dict(person=people, shop=350, landlord=200, employer=60)
    kind = np.repeat(np.arange(4), list(size.values()))
    n = len(kind)
    ids = {g: np.flatnonzero(kind == i) for i, g in enumerate(GROUPS)}
    person = ids["person"]
    age = rng.gamma(1.6, 900, n).clip(5, 9000)
    role = np.full(n, "ordinary", dtype=object)
    ring = np.full(n, -1)
    log = []

    def pay(when, source, target, amount):
        when, source, target, amount = np.broadcast_arrays(when, source, target, amount)
        ok = (when >= 0) & (when < DAYS) & (source != target)
        log.append(np.column_stack([when[ok], source[ok], target[ok], np.round(amount[ok], 2)]))

    # ---- everyday life
    works = person[rng.random(people) < .72]
    boss, wage, first = rng.choice(ids["employer"], len(works)), rng.lognormal(7.35, .35, len(works)), rng.uniform(0, 14, len(works))
    for k in range(7):
        pay(first + 14 * k, boss, works, wage)
    rents = person[rng.random(people) < .38]
    home, rent, due = rng.choice(ids["landlord"], len(rents)), rng.normal(1500, 350, len(rents)).clip(500), rng.normal(1, 1.2, len(rents)).clip(0, 6)
    for month in range(3):
        pay(30 * month + due, rents, home, rent)
        pay(30 * month + rng.uniform(3, 9, 200), ids["landlord"], BILLS, np.bincount(np.searchsorted(ids["landlord"], home), rent, 200) * rng.uniform(.6, .95, 200))
    buys = rng.poisson(6, people)
    shopper = np.repeat(person, buys)
    favourite = rng.zipf(1.6, len(shopper)) % 350
    spend = rng.lognormal(3.4, .8, len(shopper))
    when = rng.uniform(0, DAYS, len(shopper))
    pay(when, shopper, ids["shop"][favourite], spend)
    income = np.bincount(favourite, spend, 350) / 13
    for week in range(13):                                          # shops pay suppliers and owners quickly
        pay(7 * week + rng.uniform(5, 7, 350), ids["shop"], rng.choice(ids["shop"], 350), income * rng.uniform(.2, .5, 350))
        pay(7 * week + rng.uniform(5, 7, 350), ids["shop"], CASH, income * rng.uniform(.2, .5, 350))
    circle = np.sort(rng.random(people)).argsort()
    ties = np.column_stack([np.repeat(np.arange(people), 5), (np.repeat(np.arange(people), 5) + rng.integers(1, 40, 5 * people)) % people])
    ties = person[circle[ties]]
    count = rng.poisson(1.1, len(ties))
    a, b = np.repeat(ties, count, axis=0).T
    swap = rng.random(len(a)) < .45
    pay(rng.uniform(0, DAYS, len(a)), np.where(swap, b, a), np.where(swap, a, b), rng.lognormal(3.9, .8, len(a)))
    for target, rate, size_ in ((CASH, 2.2, 4.6), (BILLS, 4.5, 4.8), (EXCHANGE, .12, 5.6)):
        k = rng.poisson(rate, people)
        pay(rng.uniform(0, DAYS, k.sum()), np.repeat(person, k), target, rng.lognormal(size_, .7, k.sum()))

    # ---- larger one-off payments: loans, gifts, used cars, shared trips. Many are spent or passed on within days
    k = rng.poisson(.9, people)
    receiver = np.repeat(person, k)
    size_, when = rng.lognormal(6.4, .8, len(receiver)), rng.uniform(0, DAYS - 5, len(receiver))
    pay(when, rng.choice(person, len(receiver)), receiver, size_)
    moves = rng.random(len(receiver)) < .55
    onward = np.where(rng.random(len(receiver)) < .45, rng.choice(person, len(receiver)), rng.choice([CASH, BILLS, EXCHANGE], len(receiver), p=[.35, .45, .2]))
    pay((when + rng.exponential(1.5, len(receiver)))[moves], receiver[moves], onward[moves], (size_ * rng.uniform(.6, 1, len(receiver)))[moves])

    # ---- honest lookalikes
    free = list(rng.permutation(person))
    take = lambda k: np.array([free.pop() for _ in range(k)])
    for _ in range(25):                                             # savings clubs: everyone pays one member, in turn
        club = take(rng.integers(7, 13))
        role[club] = "savings club"
        share = rng.choice([200, 300, 500, 800])
        for turn in range(6):
            day, winner = 14 * turn + rng.uniform(0, 5), club[turn % len(club)]
            pay(day + rng.uniform(0, 2, len(club)), club, winner, share)
            pay(day + rng.uniform(2, 4), winner, rng.choice([CASH, BILLS]), share * (len(club) - 1) * rng.uniform(.6, 1))
    for host in take(70):                                           # organisers collect, then pay a supplier
        role[host] = "organiser"
        guests, day = rng.choice(person, rng.integers(8, 35)), rng.uniform(5, 75)
        each = rng.uniform(25, 300)
        pay(day + rng.uniform(-5, 0, len(guests)), guests, host, each)
        pay(day + rng.uniform(0, 1.5), host, rng.choice(np.append(ids["shop"], [BILLS])), each * len(guests) * rng.uniform(.9, 1))
    students = take(120)                                            # new accounts, family money in, tuition out
    role[students], age[students] = "student", rng.uniform(5, 150, 120)
    for s in students:
        family, day, fee = rng.choice(person, rng.integers(1, 5)), rng.uniform(0, 80), rng.uniform(2500, 9000)
        pay(day + rng.uniform(0, 1.5, len(family)), family, s, fee / len(family))
        pay(day + rng.uniform(1.5, 4), s, BILLS, fee * rng.uniform(.85, 1))
    for helper in take(150):                                        # collect for relatives or roommates and pay on
        role[helper] = "helper"
        family, keeper = rng.choice(person, rng.integers(2, 6)), rng.choice(person)
        for _ in range(rng.integers(2, 6)):
            day, each = rng.uniform(0, 85), rng.uniform(100, 1200)
            givers = rng.choice(family, rng.integers(1, len(family) + 1), replace=False)
            pay(day + rng.uniform(0, 1, len(givers)), givers, helper, each)
            pay(day + rng.uniform(1, 3), helper, keeper if rng.random() < .6 else rng.choice([CASH, BILLS, EXCHANGE]), each * len(givers) * rng.uniform(.9, 1))
    for trader in take(100):                                        # buy and sell crypto with money from friends
        role[trader] = "crypto trader"
        k = rng.integers(3, 12)
        day, each = rng.uniform(0, 85, k), rng.lognormal(6.2, .6, k)
        pay(day, rng.choice(person, k), trader, each)
        pay(day + rng.uniform(.1, 3, k), trader, EXCHANGE, each * rng.uniform(.8, 1, k))
    for seller in take(120):                                        # sell used goods to strangers
        role[seller] = "seller"
        k = rng.integers(8, 25)
        pay(rng.uniform(0, DAYS, k), rng.choice(person, k), seller, rng.lognormal(4.6, .7, k))

    # ---- rings
    for r in range(rings):
        style = styles[r % len(styles)]
        crew = take(rng.integers(5, 11))
        heads = take(2 if style == "layered" else 1)
        role[crew], role[heads] = "mule", "controller"
        ring[crew], ring[heads] = r, r
        if style == "fast":
            new = crew[rng.random(len(crew)) < .7]
            age[new] = rng.uniform(5, 120, len(new))
        first_layer = crew if style != "layered" else crew[: max(3, len(crew) * 3 // 5)]
        second_layer = crew[len(first_layer):]
        start = rng.uniform(5, 45)
        for mule in first_layer:
            victims = rng.integers(2, 7) if style != "layered" else rng.integers(5, 13)
            for victim in rng.choice(person, victims):
                t = start + rng.uniform(0, 35)
                amount = rng.uniform(150, 700) if style == "layered" else rng.lognormal(6.9, .5)
                pay(t, victim, mule, amount)
                onward = amount * rng.uniform(.90, .97)
                parts = 1 if style == "fast" else rng.integers(1, 4)
                wait = dict(fast=(.04, .5), patient=(.8, 4.0), layered=(.3, 2.5))[style]
                for piece in rng.dirichlet(np.full(parts, 4.0)) * onward:
                    left = t + rng.uniform(*wait)
                    if len(second_layer):
                        middle, head = rng.choice(second_layer), rng.choice(heads)
                        pay(left, mule, middle, piece)
                        t2 = left + rng.uniform(*wait)
                        pay(t2, middle, head, piece * .95)
                        left, piece = t2, piece * .95
                    else:
                        head = heads[0]
                        pay(left, mule, head, piece)
                    if rng.random() < .85:
                        pay(left + rng.uniform(*wait), head, rng.choice([CASH, EXCHANGE], p=[.4, .6]), piece * rng.uniform(.9, 1))

    tx = pd.DataFrame(np.concatenate(log), columns=["day", "source", "target", "amount"]).sort_values("day", ignore_index=True)
    tx = tx.astype({"source": int, "target": int})
    accounts = pd.DataFrame(dict(kind=np.array(GROUPS)[kind], age=age, role=role, ring=ring, mule=(ring >= 0).astype(int)))
    return tx[tx.amount > 0].reset_index(drop=True), accounts


if __name__ == "__main__":
    tx, accounts = network(1)
    print(len(tx), "payments,", len(accounts), "accounts")
    print(accounts.role.value_counts().to_string())
