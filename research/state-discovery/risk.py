from collections import defaultdict
from fractions import Fraction


def survival(visits):
    states = {(0, 0, 0, 0): 1}
    counts = []
    for t in range(1, visits + 1):
        later = defaultdict(int)
        fresh = t * (t + 1)
        for (i, a, j, b), count in states.items():
            if not i or 19**a * fresh < i * (i + 1) * 10 ** (t - i):
                i, a = t, 0
            if not j or 19**b * fresh < j * (j + 1) * 10 ** (t - j):
                j, b = t, 0
            for bit in (0, 1):
                u, v = a + bit, b + 1 - bit
                if 19**u < 15000 * i * (i + 1) * 10 ** (
                    t - i + 1
                ) and 19**v < 15000 * j * (j + 1) * 10 ** (t - j + 1):
                    later[i, u, j, v] += count
        states = later
        counts.append(sum(states.values()))
    return counts


def fixed_risk():
    counts = survival(60)
    return {
        "surviving": counts,
        "alarm_probability": float(1 - Fraction(counts[-1], 2**60) ** 75),
    }


if __name__ == "__main__":
    print(fixed_risk())
