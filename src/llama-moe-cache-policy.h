#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

// Cumulative counters at the boundaries of a timing window.
struct llama_moe_cache_sample {
    int64_t wall_us    = 0;
    int64_t outside_us = 0;
    int64_t cpu_us     = 0;
    double  upload_us  = 0; // estimated transfer time of the host work, divided by experts per token
};

// Compare two splits in A, B, B, A order so that a steady change in decode time cannot win both pairs.
class llama_moe_cache_policy {
public:
    // CPU quota in 1/65536 and admission cost in half tokens of expert work.
    std::array<int32_t, 2> params(int32_t share_q) const {
        const int32_t step = std::min({ 1638, share_q/2, (65536 - share_q)/2 });
        return { share_q + current.level*step, current.cost };
    }

    bool needs_sample(int64_t n_tokens) const {
        return n_tokens == width && pos >= -1 && (pos + 1) % window == 0;
    }

    int64_t rejected() const {
        return n_rejected;
    }

    // Compare only like-sized microbatches. A split or missing measurement cancels a trial.
    bool observe(int64_t us, int64_t n_tokens, const llama_moe_cache_sample & sample) {
        const split before = current;
        if (us <= 0) {
            return cancel();
        }
        if (width != n_tokens) {
            width = n_tokens;
            pos = -window;
            best = current = {};
            trial = { 1, 4 };
        }
        if (pos < 0) {
            if (++pos == 0) {
                previous = sample;
            }
            return current != before;
        }
        samples[pos % window] = us;
        if (++pos % window != 0) {
            return false;
        }
        const auto start = previous;
        previous = sample;
        const int64_t elapsed = sample.wall_us - start.wall_us;
        const bool busy = start.wall_us > 0 && elapsed > 0 && sample.outside_us - start.outside_us > 4*elapsed;
        std::sort(samples.begin(), samples.end());
        if (busy || samples[3*window/4] > 1.5*samples[window/4]) {
            ++n_rejected;
            return cancel();
        }

        const int phase = pos/window;
        time[phase - 1] = samples[window/2];
        if (phase == 1) {
            // Price one upload against the CPU time it can replace. Do not change the control during a trial.
            const int64_t cpu = sample.cpu_us - start.cpu_us;
            const double upload = sample.upload_us - start.upload_us;
            const double ratio = cpu >= 1000 && upload > 0 ? upload/cpu : 1.0;
            trial.cost = (int32_t) std::clamp((1 << (trial.level + 1))*ratio + 0.5, 1.0, 8.0);
            current = trial;
        } else if (phase == 3) {
            current = best;
        } else if (phase == 4) {
            const int direction = best.level == 0 ? trial.level : best.level;
            if (time[1]*1.02 < time[0] && time[2]*1.02 < time[3]) {
                best = trial;
            }
            current = best;
            trial.level = best.level == 0 ? -direction : 0;
            pos = -4*window;
        }
        return current != before;
    }

private:
    struct split {
        int level = 0;
        int cost  = 2;

        bool operator!=(const split & other) const {
            return level != other.level || cost != other.cost;
        }
    };

    bool cancel() {
        pos = -window;
        const bool changed = current != best;
        current = best;
        return changed;
    }

    static constexpr int window = 16;
    int64_t width = 0;
    int64_t n_rejected = 0;
    int pos = -window;
    split current;
    split best;
    split trial = { 1, 4 };
    llama_moe_cache_sample previous;
    std::array<int64_t, window> samples;
    std::array<int64_t, 4> time;
};

// The next host layer need not be adjacent. Learn the order from the actual calls.
class llama_moe_cache_prefetch {
public:
    struct hint {
        int32_t layer  = -1;
        int32_t expert = -1;
    };

    explicit llama_moe_cache_prefetch(int32_t n_layers) : layers(n_layers) {}

    hint observe(int32_t il, const int32_t * ids, int64_t n) {
        if (last >= 0) {
            layers[last].next = il > last ? il : -1;
        }
        last = il;
        auto & l = layers[il];
        int32_t first = -1;
        l.repeated = false;
        for (int64_t i = 0; i < n; ++i) {
            if (ids[i] < 0) {
                continue;
            }
            if (ids[i] == l.expert) {
                l.repeated = true;
                break;
            }
            if (first < 0) {
                first = ids[i];
            }
        }
        if (!l.repeated) {
            l.expert = first;
        }
        hits += expected == il && l.repeated;
        expected = -1;
        if (l.next >= 0 && layers[l.next].repeated) {
            ++predictions;
            expected = l.next;
            return { l.next, layers[l.next].expert };
        }
        return {};
    }

    int64_t predictions = 0;
    int64_t hits = 0;

private:
    struct entry {
        int32_t next   = -1;
        int32_t expert = -1;
        bool repeated  = false;
    };
    std::vector<entry> layers;
    int32_t last     = -1;
    int32_t expected = -1;
};
