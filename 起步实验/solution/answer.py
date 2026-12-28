"""完成自己的版本后再读。每轮维护当前连续长度和历史最大长度。"""


def longest_run(values, limit):
    current = best = 0
    for x in values:
        if x > limit:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best
