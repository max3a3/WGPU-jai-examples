// Structural scan of a WGSL module: free value names, declared identifiers and function names.

#scope_module

// What the source scan found.
WGSL_Scan :: struct {
    free_names: [..] string;
    identifiers: [..] string;
    functions: [..] string;
    error: string;
}

WGSL_Scan_State :: struct {
    result: WGSL_Scan;
    globals: [..] string;
    locals: [..] string;
    block_starts: [..] s64;
    fn_depth: s32;
}

// Tokenizes the source, then walks its declarations and bodies to collect free value names.
scan_wgsl_source :: (source: string, entry: string) -> result: WGSL_Scan, success: bool {
    tokens, tokens_ok, token_error := scan_wgsl_tokens(source);

    if !tokens_ok {
        result.error = token_error;
        return result, false;
    }

    defer array_free(tokens);

    state: WGSL_Scan_State;
    defer array_free(state.globals);
    defer array_free(state.locals);
    defer array_free(state.block_starts);

    index: s64;

    while index < tokens.count {
        token := *tokens[index];

        if token.kind == .IDENT {
            if token.text == "fn" {
                if !scan_function(tokens, *index, *state) return wgsl_scan_reject(state.result);
                continue;
            }

            if token.text == "struct" {
                if !scan_struct(tokens, *index, *state) return wgsl_scan_reject(state.result);
                continue;
            }

            if token.text == "alias" {
                scan_alias(tokens, *index, *state);
                continue;
            }

            if token.text == "let" || token.text == "var" || token.text == "const" {
                scan_variable(tokens, *index, *state);
                continue;
            }

            name := token.text;
            wgsl_name_add_unique(*state.result.identifiers, name);

            is_selector := index > 0 && tokens[index - 1].text == ".";
            if !is_selector && !wgsl_name_in(state.globals, name) && !wgsl_name_in(state.locals, name) {
                wgsl_name_add_unique(*state.result.free_names, name);
            }

            index += 1;
            continue;
        }

        if token.kind != .PUNCT {
            index += 1;
            continue;
        }

        if token.text == "{" && state.fn_depth > 0 {
            state.fn_depth += 1;
            array_add(*state.block_starts, state.locals.count);
        } else if token.text == "}" && state.fn_depth > 0 {
            if state.block_starts.count > 0 {
                restore := state.block_starts[state.block_starts.count - 1];
                array_resize(*state.block_starts, state.block_starts.count - 1);
                array_resize(*state.locals, restore);
            }

            state.fn_depth -= 1;
            if state.fn_depth == 0 array_resize(*state.locals, 0);
        } else if token.text == "@" {
            scan_attribute(tokens, *index, *state);
            continue;
        }

        index += 1;
    }

    if state.fn_depth != 0 || state.block_starts.count != 0 {
        state.result.error = sprint("TypeGPU: the compute source has unbalanced braces");
        return wgsl_scan_reject(state.result);
    }

    if !wgsl_name_in(state.result.functions, entry) {
        state.result.error = sprint("TypeGPU: the compute source has no function named '%'", entry);
        return wgsl_scan_reject(state.result);
    }

    return state.result, true;
}

// Consumes an attribute: `@`, its identifier and a parenthesized argument list when present.
scan_attribute :: (tokens: [] WGSL_Token, index: *s64, state: *WGSL_Scan_State) {
    index.* += 1;

    if index.* < tokens.count && tokens[index.*].kind == .IDENT {
        wgsl_name_add_unique(*state.result.identifiers, tokens[index.*].text);
        index.* += 1;
    }

    if index.* < tokens.count && tokens[index.*].text == "(" {
        index.* = skip_balanced(tokens, index.*, "(", ")");
    }
}

scan_function :: (tokens: [] WGSL_Token, index: *s64, state: *WGSL_Scan_State) -> bool {
    keyword := tokens[index.*];
    index.* += 1;

    if index.* >= tokens.count || tokens[index.*].kind != .IDENT {
        state.result.error = wgsl_error(keyword, "expected a function name");
        return false;
    }

    function_name := tokens[index.*].text;
    wgsl_name_add_unique(*state.globals, function_name);
    wgsl_name_add_unique(*state.result.functions, function_name);
    wgsl_name_add_unique(*state.result.identifiers, function_name);
    index.* += 1;

    if index.* >= tokens.count || tokens[index.*].text != "(" {
        state.result.error = wgsl_error(keyword, "expected a parameter list");
        return false;
    }

    index.* += 1;
    scan_parameters(tokens, index, state);

    while index.* < tokens.count && tokens[index.*].text != "{" {
        if tokens[index.*].kind == .IDENT wgsl_name_add_unique(*state.result.identifiers, tokens[index.*].text);
        index.* += 1;
    }

    if index.* >= tokens.count {
        state.result.error = wgsl_error(keyword, "expected a function body");
        return false;
    }

    state.fn_depth = 1;
    array_add(*state.block_starts, state.locals.count);
    index.* += 1;

    return true;
}

// Walks a parameter list after its opening `(`. Parameter names are locals; every identifier in
// annotations and types is recorded.
scan_parameters :: (tokens: [] WGSL_Token, index: *s64, state: *WGSL_Scan_State) {
    paren_depth: s32 = 1;

    while index.* < tokens.count && paren_depth > 0 {
        current := *tokens[index.*];

        if current.text == "(" {
            paren_depth += 1;
            index.* += 1;
            continue;
        }

        if current.text == ")" {
            paren_depth -= 1;
            index.* += 1;
            continue;
        }

        if current.text == "@" {
            scan_attribute(tokens, index, state);
            continue;
        }

        if current.text == "," {
            index.* += 1;
            continue;
        }

        if paren_depth == 1 && current.kind == .IDENT {
            wgsl_name_add_unique(*state.locals, current.text);
            wgsl_name_add_unique(*state.result.identifiers, current.text);
            index.* += 1;

            if index.* < tokens.count && tokens[index.*].text == ":" {
                index.* += 1;

                while index.* < tokens.count && tokens[index.*].text != "," && tokens[index.*].text != ")" {
                    if tokens[index.*].kind == .IDENT wgsl_name_add_unique(*state.result.identifiers, tokens[index.*].text);
                    if tokens[index.*].text == "(" index.* = skip_balanced(tokens, index.*, "(", ")");
                    else index.* += 1;
                }
            }

            continue;
        }

        index.* += 1;
    }
}

scan_struct :: (tokens: [] WGSL_Token, index: *s64, state: *WGSL_Scan_State) -> bool {
    keyword := tokens[index.*];
    index.* += 1;

    if index.* < tokens.count && tokens[index.*].kind == .IDENT {
        wgsl_name_add_unique(*state.globals, tokens[index.*].text);
        wgsl_name_add_unique(*state.result.identifiers, tokens[index.*].text);
        index.* += 1;
    }

    while index.* < tokens.count && tokens[index.*].text != "{" {
        if tokens[index.*].kind == .IDENT wgsl_name_add_unique(*state.result.identifiers, tokens[index.*].text);
        index.* += 1;
    }

    if index.* >= tokens.count {
        state.result.error = wgsl_error(keyword, "expected a struct body");
        return false;
    }

    depth: s32;

    while index.* < tokens.count {
        if tokens[index.*].text == "{" depth += 1;
        else if tokens[index.*].text == "}" {
            depth -= 1;
            if depth == 0 {
                index.* += 1;
                break;
            }
        }
        if tokens[index.*].kind == .IDENT wgsl_name_add_unique(*state.result.identifiers, tokens[index.*].text);
        index.* += 1;
    }

    return true;
}

// Handles an alias declaration: records the name and skips to its `;`.
scan_alias :: (tokens: [] WGSL_Token, index: *s64, state: *WGSL_Scan_State) {
    index.* += 1;

    if index.* < tokens.count && tokens[index.*].kind == .IDENT {
        wgsl_name_add_unique(*state.globals, tokens[index.*].text);
        wgsl_name_add_unique(*state.result.identifiers, tokens[index.*].text);
        index.* += 1;
    }

    while index.* < tokens.count && tokens[index.*].text != ";" index.* += 1;
    index.* += 1;
}

// Handles a `let`, `var` or `const` declaration: records the declared name in the current scope and
// every identifier in its type.
scan_variable :: (tokens: [] WGSL_Token, index: *s64, state: *WGSL_Scan_State) {
    keyword := tokens[index.*].text;
    index.* += 1;

    if keyword == "var" && index.* < tokens.count && tokens[index.*].text == "<" {
        index.* = skip_balanced(tokens, index.*, "<", ">");
    }

    if index.* >= tokens.count || tokens[index.*].kind != .IDENT {
        return;
    }

    declared := tokens[index.*].text;
    wgsl_name_add_unique(*state.result.identifiers, declared);

    if state.fn_depth > 0 wgsl_name_add_unique(*state.locals, declared);
    else wgsl_name_add_unique(*state.globals, declared);

    index.* += 1;

    if index.* >= tokens.count || tokens[index.*].text != ":" {
        return;
    }

    index.* += 1;

    while index.* < tokens.count && tokens[index.*].text != "=" && tokens[index.*].text != ";" {
        if tokens[index.*].kind == .IDENT wgsl_name_add_unique(*state.result.identifiers, tokens[index.*].text);
        if tokens[index.*].text == "<" index.* = skip_balanced(tokens, index.*, "<", ">");
        else index.* += 1;
    }
}

// Frees a rejected scan's arrays but keeps its diagnostic for the caller.
wgsl_scan_reject :: (scan_arg: WGSL_Scan) -> result: WGSL_Scan, success: bool {
    result = scan_arg;
    array_reset(*result.free_names);
    array_reset(*result.identifiers);
    array_reset(*result.functions);
    return result, false;
}
