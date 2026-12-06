// Render llama.cpp's native "systemone" template for pplx-decider noul questions, outside the server.
//
// llama-server does not expose the prompt it renders for /v1/systemone. This program builds the same
// template input as server_decision_context::render() (tools/server/server-decision.cpp at the llama.cpp
// commit it is built against) for a pplx-decider noul question, runs llama.cpp's own Jinja engine,
// and prints the prompt, so it can be compared byte for byte with the Python rendering (torenia.decision).
//
// Scope: text-only noul questions; no images, no marker replacement (pplx-decider has no text marker).
// Usage: render_systemone TEMPLATE_FILE < requests.jsonl > prompts.jsonl
//   each input line: {"state": ..., "instructions": ..., "criteria": {"false": ..., "true": ...}}
//   each output line: the rendered prompt as a JSON string

#include "chat.h"
#include "json.h"
#include "jinja/runtime.h"
#include "jinja/value.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "usage: render_systemone TEMPLATE_FILE < requests.jsonl\n";
        return 2;
    }
    std::ifstream file(argv[1]);
    std::stringstream source;
    source << file.rdbuf();
    const common_chat_template tmpl(source.str(), "", "");

    // pplx-decider labels are A..Z then AA..ZZ; a noul question uses the first two, false then true
    const char * labels[] = {"A", "B"};
    std::string line;
    while (std::getline(std::cin, line)) {
        const common_json request  = common_json::parse(line);
        const common_json criteria = request.contains("criteria") ? request.at("criteria") : common_json();
        common_json options = common_json::array();
        int i = 0;
        for (const char * key : {"false", "true"}) {
            common_json option = common_json::object();
            option["key"]         = key;
            option["description"] = criteria.is_object() && criteria.contains(key) ? criteria.at(key) : common_json();
            option["label"]       = labels[i++];
            options.push_back(option);
        }
        common_json inp = common_json::object();
        inp["id"]           = "q";
        inp["type"]         = "noul";
        inp["instructions"] = request.at("instructions");
        inp["state"]        = request.at("state");
        inp["options"]      = options;
        inp["images"]       = common_json::array();

        jinja::context ctx(tmpl.source());
        jinja::global_from_json(ctx, inp, false);
        jinja::runtime runtime(ctx);
        const jinja::value results = runtime.execute(tmpl.prog);
        const std::string prompt = jinja::runtime::gather_string_parts(results)->as_string().str();
        common_json out = prompt;
        std::cout << out.dump() << "\n";
    }
    return 0;
}
