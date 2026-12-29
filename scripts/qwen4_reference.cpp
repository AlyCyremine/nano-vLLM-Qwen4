// Q1 reference. Compile against llama.cpp b13735 with its matching shared libraries.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace std;
using Clock = chrono::steady_clock;
using Tokens = vector<llama_token>;
static double elapsed(Clock::time_point t) {
    return chrono::duration<double>(Clock::now() - t).count();
}
static void require(bool ok, const string & msg) {
    if (!ok) throw runtime_error(msg);
}
static string read_text(const fs::path & path) {
    ifstream in(path, ios::binary);
    require(in.good(), path.string());
    return string(istreambuf_iterator<char>(in), {});
}
static void write_ids(ostream & out, const Tokens & ids) {
    out << "[";
    for (size_t i = 0; i < ids.size(); ++i) out << (i ? "," : "") << ids[i];
    out << "]";
}
struct Trace {
#ifdef Q3_DECODE
    static constexpr int steps = 33;
#else
    static constexpr int steps = 2;
#endif
    fs::path out;
    int step = -1;
    int count = 0;
};
static bool capture(ggml_tensor * t, bool ask, void * user) {
    auto & tr = *static_cast<Trace *>(user);
    static const set<string> wanted{
#ifdef Q3_TRACE
        "hc_mixed-0", "hc_mixed-1", "ffn_shexp_gated-0", "ffn_shexp_gated-1",
        "shared_expert_gate_sigmoid-0", "shared_expert_gate_sigmoid-1",
#endif
        "model.input_embed", "hc_init", "linear_attn_out-0", "ffn_moe_out-0",
        "ffn_out-0", "l_last-0", "l_last-1", "ple_embd", "ple_gate-1",
        "ple_gated_value-1", "ple_conv_out-1",
        "ffn_moe_topk-1", "ffn_moe_weights-1", "ffn_moe_logits-1",
        "ffn_moe_weights_norm-1", "ffn_moe_out-1", "ffn_out-1",
        "indexer_k_raw-3", "indexer_k-3", "indexer_q-3", "indexer_score-3",
        "indexer_top_k-3", "indexer_sel-3", "q_qsa-3",
        "l_last-2", "attn_output-3", "l_last-3", "l_last-39", "result_norm",
        "ffn_moe_topk-0", "ffn_moe_weights-0", "ffn_moe_logits-0", "ffn_moe_weights_norm-0"
    };
    const string name = t->name;
#ifdef Q3_DECODE
    if (ask && name.rfind("hc_mixed-", 0) != 0 && name.rfind("ffn_moe_", 0) != 0
            && name.rfind("ffn_out-", 0) != 0) return false;
#endif
    if (ask) return tr.step >= 0 && tr.step < Trace::steps && wanted.count(name);
    if (!wanted.count(name) || tr.step < 0 || tr.step >= Trace::steps) return true;
    const auto stem = to_string(tr.step) + "-" + name + "-" + to_string(tr.count++);
    vector<char> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    ofstream raw(tr.out / (stem + ".bin"), ios::binary);
    raw.write(buf.data(), buf.size());
    raw.close();
    ofstream index(tr.out / "tensors.tsv", ios::app);
    index << stem << '\t' << ggml_type_name(t->type) << '\t' << buf.size();
    for (auto v : t->ne) index << '\t' << v;
    for (auto v : t->nb) index << '\t' << v;
    index << '\n';
    return raw.good() && index.good();
}

#ifdef Q7_REF
#include <charconv>
#include <sstream>
static int number(const string & s, int minimum = 0) {
    int value;
    const auto end = s.data() + s.size();
    const auto parsed = from_chars(s.data(), end, value);
    require(parsed.ec == errc{} && parsed.ptr == end && s.front() != '-' && value >= minimum,
            "invalid integer: " + s);
    return value;
}

static Tokens read_prompt(const fs::path & file, int n_ctx, int max_new) {
    ifstream input(file);
    require(input.good(), "cannot open IDS_FILE");
    Tokens ids;
    string field;
    while (getline(input, field, ',')) {
        istringstream words(field);
        string word;
        require(bool(words >> word), "empty ID field");
        do {
            require(ids.size() < size_t(n_ctx - max_new), "prompt + MAX_NEW exceeds N_CTX");
            ids.push_back(number(word));
        } while (words >> word);
        require(input.eof() || input.peek() != EOF, "trailing comma");
    }
    require(input.eof() && !input.bad() && !ids.empty(), "invalid or empty IDS_FILE");
    return ids;
}
#endif

static void process(llama_context * ctx, llama_batch_ext * batch, const Tokens & ids, int pos,
                    bool output_logits = true) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < int(ids.size()); ++i) {
        int idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        llama_pos p = pos+i;
        require(idx >= 0 && llama_batch_ext_set_pos(batch, idx, &p)
                && llama_batch_ext_set_output_logits(batch, idx, output_logits && i+1 == int(ids.size())), "batch");
    }
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "llama_process failed");
    llama_synchronize(ctx);
}

static void generate(llama_context * ctx, llama_batch_ext * batch, const llama_vocab * vocab,
                     const Tokens & prompt, const set<int> & stops, int limit, Trace & tr, ostream & out) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
    Tokens step = prompt;
    const auto start = Clock::now();
    double first = 0;
    int pos = 0;
    bool stopped = false;
    int n = llama_vocab_n_tokens(vocab);
    vector<int> ranking(n);
    iota(ranking.begin(), ranking.end(), 0);
    out << ",\"steps\":[";
#ifdef Q7_REF
    Tokens generated;
    require(n >= 10, "vocabulary too small");
    while (step.size() - pos > 128) {
        process(ctx, batch, Tokens(step.begin()+pos, step.begin()+pos+128), pos, false);
        pos += 128;
    }
    step.erase(step.begin(), step.begin()+pos);
#endif
    for (int i = 0; i < limit; ++i) {
        tr.step = i;
        process(ctx, batch, step, pos);
        pos += step.size();
        const float * logits = llama_get_logits_ith(ctx, -1);
        require(logits && all_of(logits, logits+n, [](float x){ return isfinite(x); }), "Invalid logits");
        partial_sort(ranking.begin(), ranking.begin()+10, ranking.end(), [&](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        if (!i) first = elapsed(start);
        out << (i ? "," : "") << "{\"position\":" << (pos-1) << ",\"top10\":[";
        for (int k = 0; k < 10; ++k) {
            int id = ranking[k];
            out << (k ? "," : "") << "[" << id << "," << logits[id] << "]";
        }
        out << "]}";
        int best = ranking[0];
#ifdef Q7_REF
        generated.push_back(best);
#endif
        if (stops.count(best)) {
            stopped = true;
            break;
        }
        step.assign(1, best);
    }
    out << "],\"stop\":\"" << (stopped ? "eos" : "length")
        << "\",\"first_s\":" << first << ",\"total_s\":" << elapsed(start);
#ifdef Q7_REF
    out << ",\"tokens\":";
    write_ids(out, generated);
#endif
}

int main(int argc, char ** argv) try {
#ifdef Q7_REF
    require(argc >= 8, "q7_ref MODEL IDS_FILE NEW_OUT_DIR N_CTX MAX_NEW THREADS EOS_ID...");
    const fs::path out = argv[3];
    const int n_ctx = number(argv[4], 2), max_new = number(argv[5], 1), threads = number(argv[6], 1);
    require(max_new < n_ctx, "MAX_NEW must be smaller than N_CTX");
    const Tokens ids = read_prompt(argv[2], n_ctx, max_new);
    require(!fs::exists(out), "existing output");
    const string mode = "B";
    constexpr bool only = false;
    constexpr int layers = 40;
#else
    require(argc > 6, "q1_ref MODEL INPUT_DIR NEW_OUT_DIR {vocab|trace|A|B|C|D|36} THREADS EOS_ID...");
    const fs::path in = argv[2], out = argv[3];
    const string mode = argv[4];
    const set<string> modes{"vocab","trace","A","B","C","D","36"};
    require(modes.count(mode) && fs::create_directory(out), "invalid mode or existing output");
    const bool only = mode == "vocab";
    const int layers = (mode == "36" ? 36 : (mode == "A" || mode == "trace") ? 37 : 40);
#endif
    ggml_backend_load_all();
    llama_backend_init();
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(cpu && (only || gpu), "missing CPU or GPU backend");
    vector<string> patterns;
    vector<llama_model_tensor_buft_override> overrides;
    for (int i = 0; i < layers; ++i) {
        patterns.push_back("blk\\." + to_string(i) + "\\.ffn_(gate|up|down)_exps\\.weight");
    }
    for (const auto & pattern : patterns)
        overrides.push_back({pattern.c_str(), ggml_backend_dev_buffer_type(cpu)});
    overrides.push_back({nullptr, nullptr});
    auto mp = llama_model_default_params();
    mp.tensor_buft_overrides = overrides.data();
    mp.n_gpu_layers = only ? 0 : 99;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.vocab_only = only;
    const auto start = Clock::now();
    auto model = llama_model_load_from_file(argv[1], mp);
    require(model, "load model");
    auto vocab = llama_model_get_vocab(model);
    Tokens eog;
    for (int i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
        if (llama_vocab_is_eog(vocab, i)) eog.push_back(i);
    }
    set<int> stops;
#ifdef Q7_REF
    require(*max_element(ids.begin(), ids.end()) < llama_vocab_n_tokens(vocab), "ID outside vocabulary");
    for (int i = 7; i < argc; ++i) {
        auto id = number(argv[i]);
#else
    for (int i = 6; i < argc; ++i) {
        auto id = stoi(argv[i]);
#endif
        require(find(eog.begin(), eog.end(), id) != eog.end(), "stop ID absent from GGUF EOG");
        stops.insert(id);
    }
    Trace tr{out};
    auto cp = llama_context_default_params();
#ifdef Q7_REF
    cp.n_ctx = n_ctx;
    cp.n_batch = 128;
    cp.n_threads = cp.n_threads_batch = threads;
#else
    cp.n_ctx = 1024;
    cp.n_batch = 1024;
    cp.n_threads = cp.n_threads_batch = stoi(argv[5]);
#endif
    cp.n_ubatch = 128;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.moe_cache_size = (mode == "C" || mode == "D") ? (1ULL << 30) : 0;
    cp.moe_cache_cpu_share = mode == "D" ? 0.5f : 0.f;
    if (mode == "trace") {
        cp.cb_eval = capture;
        cp.cb_eval_user_data = &tr;
    }
    auto ctx = only ? nullptr : llama_init_from_model(model, cp);
    require(only || ctx, "init context");
    auto batch = only ? nullptr : llama_batch_ext_init(ctx);
    require(only || batch, "init batch");
#ifdef Q7_REF
    require(fs::create_directory(out), "cannot create NEW_OUT_DIR");
#endif
    ofstream meta(out / "meta.json");
    meta << "{\"mode\":\"" << mode << "\",\"layers_cpu\":" << layers
#ifdef Q7_REF
         << ",\"n_ctx\":" << cp.n_ctx << ",\"n_batch\":" << cp.n_batch << ",\"n_ubatch\":" << cp.n_ubatch
         << ",\"n_gpu_layers\":" << mp.n_gpu_layers << ",\"max_new\":" << max_new << ",\"prompt_len\":" << ids.size()
#endif
         << ",\"threads\":" << cp.n_threads << ",\"load_s\":" << elapsed(start)
         << ",\"moe_cache_bytes\":" << cp.moe_cache_size << ",\"share\":" << cp.moe_cache_cpu_share
         << ",\"vocab\":" << llama_vocab_n_tokens(vocab) << ",\"eog\":";
    write_ids(meta, eog);
    meta << ",\"stops\":";
    write_ids(meta, Tokens(stops.begin(), stops.end()));
    meta << "}\n";
    meta.close();
    ofstream results(out / "results.jsonl");
    results << setprecision(9);
#ifdef Q7_REF
    require(meta.good() && results.good(), "cannot write Q7 output");
    results << "{\"prompt_len\":" << ids.size();
    generate(ctx, batch, vocab, ids, stops, max_new, tr, results);
    results << "}" << endl;
    results.close();
    require(results.good(), "write results");
#else
    vector<string> labels{"zh","code","math","json","block","long"};
    if (mode == "trace") labels = {"zh"};
#if defined(Q3_TRACE) && !defined(Q3_DECODE)
    if (mode == "trace") labels = {"block"};
#endif
    else if (!only) {
        // After the six functional probes, collect five independent warm runs per length.
        for (int i = 0; i < 5; ++i) {
            labels.push_back("zh");
            labels.push_back("long");
        }
    }
    for (const auto & name : labels) {
        auto text = read_text(in / (name+".txt"));
        ifstream f(in / (name+".ids"));
        Tokens ids{istream_iterator<int>(f), istream_iterator<int>()};
        require(!ids.empty() && ids.size()+64 <= 1024 &&
            all_of(ids.begin(), ids.end(), [&](int x){ return x>=0 && x<llama_vocab_n_tokens(vocab); }), "bad inputs");
        Tokens actual(text.size()+8);
        int n = llama_tokenize(vocab, text.data(), text.size(), actual.data(), actual.size(), false, true);
        require(n > 0, "GGUF tokenizer failed");
        actual.resize(n);
        results << "{\"case\":\"" << name << "\",\"match\":" << (actual==ids ? "true" : "false")
                << ",\"gguf_ids\":";
#if defined(Q3_TRACE) && !defined(Q3_DECODE)
        require(mode == "trace" && actual == ids && ids.size() >= 128, "Q3 prefix");
        ids.resize(128);
        actual.resize(128);
#endif
        write_ids(results, actual);
        // Always feed the frozen HF IDs, even when the vocabularies differ.
        if (!only) generate(ctx, batch, vocab, ids, stops, mode == "trace" ? Trace::steps : 64, tr, results);
        results << "}" << endl;
        require(results.good(), "write results");
        cout << mode << " " << name << " n=" << ids.size() << " tokenizer=" << (actual==ids) << endl;
    }
#endif
    if (batch) llama_batch_ext_free(batch);
    if (ctx) llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    require(mode != "trace" || tr.count > 0, "no intermediate tensors captured");
    return 0;
} catch (const exception & e) {
    cerr << "ERROR: " << e.what() << endl;
    return 1;
}
