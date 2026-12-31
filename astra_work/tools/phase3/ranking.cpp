// Read-only expansion of the frozen champion's single-label ABI.
#include "../phase2b/engine.cpp"

extern "C" EXPORT int rank_champion(const p2::Pipeline* model, const Series* input,
                                    int mode, int count, float* probs, float* score) {
    try {
        int i = mode - p2::variants;
        if (i < 0 || i >= p2::variants || model->ver[i].rule != p2::REL ||
            model->ver[i].compact != 1 || count != int(model->packed.bias.size()))
            throw std::runtime_error("Unexpected champion layout");
        auto query = model->packed.predict(*input, 1, false);
        auto p = p2::probability(model->cal.logits(query));
        std::copy(p.begin(), p.end(), probs);
        *score = model->ver[i].score(query, model->cal);
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}
