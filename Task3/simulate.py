
from schedules import gpipe_schedule, onef1b_schedule


def simulate(schedules, dur):
    num_stages = len(schedules)

    pointer = [0] * num_stages
    stage_available = [0.0] * num_stages

    finish = {}
    busy = [0.0] * num_stages
    timeline = [[] for _ in range(num_stages)]

    while any(pointer[s] < len(schedules[s]) for s in range(num_stages)):

        progressed = False

        for s in range(num_stages):

            if pointer[s] >= len(schedules[s]):
                continue

            kind, m = schedules[s][pointer[s]]

            # Forward dependency
            if kind == "F":

                if s == 0:
                    dependency_finish = 0.0
                else:
                    dependency = ("F", s - 1, m)

                    if dependency not in finish:
                        continue

                    dependency_finish = finish[dependency]

            # Backward dependency
            else:

                if s == num_stages - 1:
                    dependency = ("F", s, m)
                else:
                    dependency = ("B", s + 1, m)

                if dependency not in finish:
                    continue

                dependency_finish = finish[dependency]

            start = max(stage_available[s], dependency_finish)

            duration = dur(kind, s, m)
            end = start + duration

            finish[(kind, s, m)] = end
            stage_available[s] = end

            busy[s] += duration

            timeline[s].append(
                (start, duration, f"{kind}{m}")
            )

            pointer[s] += 1
            progressed = True

        if not progressed:
            raise RuntimeError("Schedule contains a dependency deadlock.")

    finish_time = max(stage_available)

    idle = [
        finish_time - busy[s]
        for s in range(num_stages)
    ]

    return finish_time, busy, idle, timeline
