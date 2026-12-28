#pragma once

#include <algorithm>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ryzen_bridge {

struct GenerationLimits {
    int thinking = 0;
    bool detect_loops = false;
    bool tools = false;
    std::vector<std::string> stops;
    std::vector<int32_t> history;
    std::string pending;
    std::string marker_tail;
    bool in_call = false;
    int trailing_spaces = -1;
    bool stopped = false;

    void read(std::istream& request) {
        int count;
        if (!(request >> thinking >> detect_loops >> tools >> count) ||
            thinking < 0 || thinking > 32768 || count < 0 || count > 32)
            throw std::runtime_error("invalid generation limits");
        for (int i = 0; i < count; ++i) {
            std::string hex;
            if (!(request >> hex) || hex.empty() || hex.size() % 2 || hex.size() > 2048 ||
                hex.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw std::runtime_error("invalid stop sequence");
            std::string stop;
            for (size_t j = 0; j < hex.size(); j += 2)
                stop.push_back(static_cast<char>(std::stoi(hex.substr(j, 2), nullptr, 16)));
            stops.push_back(stop);
        }
        if (!(request >> std::ws).eof())
            throw std::runtime_error("invalid generation limits");
    }

    // Require at least six exact cycles and 96 tokens before intervening.
    bool repeated(int32_t token) {
        if (!detect_loops) return false;
        history.push_back(token);
        const auto n = history.size();
        if (n < 96) return false;
        for (size_t period = 1; period <= 128 && period * 6 <= n; ++period) {
            const auto span = std::max<size_t>(96, period * 6);
            if (history[n - 1] == history[n - 1 - period] &&
                std::equal(history.end() - span, history.end() - period, history.end() - span + period))
                return true;
        }
        return false;
    }

    bool advance(int32_t token, int count, bool forcing, bool closed) {
        if (thinking && closed) {
            thinking = 0;
            history.clear();
        } else if (!forcing && repeated(token)) {
            if (!thinking) return false;
            thinking = count;
        }
        return true;
    }

    void observe_tool(char c) {
        static const std::string open = "<tool_call>", close = "</tool_call>";
        // Preserve non-space suffixes such as a closing code fence for client validation.
        if (trailing_spaces >= 0) {
            if (c != ' ' && c != '\r' && c != '\n' && c != '\t') trailing_spaces = -1;
            else if (++trailing_spaces >= 8) stopped = true;
        }
        const auto& marker = in_call ? close : open;
        if (c == '<') marker_tail.clear();
        if (c == marker[marker_tail.size()]) marker_tail += c;
        else marker_tail.clear();
        if (marker_tail == marker) {
            if (in_call) trailing_spaces = 0;
            in_call = !in_call;
            marker_tail.clear();
        }
    }

    std::string push(const std::string& piece) {
        if (stops.empty() && !tools) return piece;
        std::string visible;
        for (char c : piece) {
            if (tools && !thinking) observe_tool(c);
            if (stopped) {
                visible += pending;
                pending.clear();
                break;
            }
            pending += c;
            size_t keep = 0;
            size_t matched = 0;
            for (const auto& stop : stops) {
                for (size_t k = std::min(stop.size(), pending.size()); k > 0; --k) {
                    if (pending.compare(pending.size() - k, k, stop, 0, k)) continue;
                    if (k == stop.size()) matched = std::max(matched, k);
                    else keep = std::max(keep, k);
                    break;
                }
            }
            if (matched) {
                visible.append(pending, 0, pending.size() - matched);
                pending.clear();
                stopped = true;
                return visible;
            }
            visible.append(pending, 0, pending.size() - keep);
            pending.erase(0, pending.size() - keep);
        }
        return visible;
    }
};

} // namespace ryzen_bridge
