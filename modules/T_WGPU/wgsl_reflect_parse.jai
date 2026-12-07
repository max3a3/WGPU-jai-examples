// Declaration indexing for CPU-only WGSL reflection. Names remain borrowed from owned source.
#scope_module

WGSL_Parse_State :: struct {
    shader: *WGSL_Reflection;
    tokens: [] WGSL_Token;
    index: s64;
    error: string;
    attributes: [..] WGSL_Attribute;
}

wgsl_index_shader :: (shader: *WGSL_Reflection) -> success: bool, error: string {
    tokens: [..] WGSL_Token;
    defer array_free(tokens);
    global_start: s32 = 1;

    for file: shader.files {
        source := file.source;
        newline_count: s32;
        for source {
            if it == #char "\n" newline_count += 1;
        }
        array_add(*shader._file_starts, global_start);
        file_tokens, tokens_ok, token_error := scan_wgsl_tokens(source);
        if !tokens_ok {
            error = sprint("TypeGPU: could not tokenize '%': %", file.path, token_error);
            free(token_error);
            return false, error;
        }
        for *token: file_tokens {
            token.line += global_start - 1;
            array_add(*tokens, token.*);
        }
        array_free(file_tokens);
        global_start += newline_count + 1;
    }

    state := WGSL_Parse_State.{ shader = shader, tokens = tokens };
    defer array_free(state.attributes);
    while state.index < tokens.count {
        token := tokens[state.index];
        if token.kind == .IDENT {
            if token.text == "struct" {
                if !wgsl_parse_struct(*state) return false, state.error;
                continue;
            }
            if token.text == "alias" {
                if !wgsl_parse_alias(*state) return false, state.error;
                continue;
            }
            if token.text == "fn" {
                if !wgsl_parse_function(*state) return false, state.error;
                continue;
            }
            if token.text == "var" {
                if !wgsl_parse_resource(*state) return false, state.error;
                continue;
            }
        }
        if token.text == "@" {
            if !wgsl_parse_attributes(*state, *state.attributes) return false, state.error;
            continue;
        }

        if state.attributes.count > 0 {
            array_free(state.attributes);
            state.attributes = [..] WGSL_Attribute.{};
        }
        state.index += 1;
        while state.index < tokens.count && tokens[state.index].text != ";" state.index += 1;
        state.index += 1;
    }

    for function, index: shader._functions {
        wgsl_collect_function_uses(tokens, *function, *shader._functions[index].calls,
                                   *shader._functions[index].references, shader);
    }

    return true, "";
}

wgsl_parse_error :: (state: *WGSL_Parse_State, token: WGSL_Token, message: string) -> bool {
    if !state.error.count {
        state.error = wgsl_reflect_error(state.shader, wgsl_token_location(state.shader, token), message);
    }
    return false;
}

wgsl_parse_attributes :: (state: *WGSL_Parse_State, attributes: *[..] WGSL_Attribute) -> bool {
    while state.index < state.tokens.count && state.tokens[state.index].text == "@" {
        at := state.tokens[state.index];
        state.index += 1;
        if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
            return wgsl_parse_error(state, at, "expected an attribute name");
        }

        attribute := WGSL_Attribute.{
            name = state.tokens[state.index].text,
            value = -1,
            argument = .NONE,
            location = wgsl_token_location(state.shader, at),
        };
        state.index += 1;

        if state.index < state.tokens.count && state.tokens[state.index].text == "(" {
            open := state.index;
            state.index = skip_balanced(state.tokens, open, "(", ")");
            if state.index <= open || state.tokens[state.index - 1].text != ")" {
                return wgsl_parse_error(state, at, "unterminated attribute argument list");
            }
            inner_count := state.index - open - 2;
            attribute.argument = .EXPRESSION;
            if inner_count == 1 {
                value, valid := wgsl_parse_u32_literal(state.tokens[open + 1]);
                if valid {
                    attribute.argument = .LITERAL;
                    attribute.value = value;
                }
            }
        }

        if attribute.name == "location" || attribute.name == "group" || attribute.name == "binding" {
            if attribute.argument != .LITERAL {
                return wgsl_parse_error(state, at, tprint("invalid @% argument; expected one nonnegative integer", attribute.name));
            }
            for existing: attributes.* if existing.name == attribute.name {
                return wgsl_parse_error(state, at, tprint("duplicate @% attribute", attribute.name));
            }
        }
        array_add(attributes, attribute);
    }
    return true;
}

wgsl_parse_type :: (state: *WGSL_Parse_State) -> type: WGSL_Type_Ref, success: bool {
    if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
        token := state.tokens[state.tokens.count - 1];
        if state.index < state.tokens.count token = state.tokens[state.index];
        wgsl_parse_error(state, token, "expected a type");
        return type, false;
    }
    token := state.tokens[state.index];
    type.name = token.text;
    type.location = wgsl_token_location(state.shader, token);
    state.index += 1;

    if state.index >= state.tokens.count || state.tokens[state.index].text != "<" return type, true;
    open := state.index;
    close := skip_balanced(state.tokens, open, "<", ">");
    if close <= open || state.tokens[close - 1].text != ">" {
        wgsl_parse_error(state, token, "unterminated generic type");
        return type, false;
    }
    type.generic = true;

    if state.tokens[open + 1].kind == .IDENT type.generic_arg = state.tokens[open + 1].text;

    if type.name == "array" {
        type.is_array = true;
        state.index = open + 1;
        element, parsed := wgsl_parse_type(state);
        if !parsed return type, false;
        type.array_element_name = element.name;
        if state.index < close && state.tokens[state.index].text == "," {
            // Fixed-size array: retain a plain positive literal count for uniform records. Other
            // expressions keep count zero and are diagnosed only if the array becomes active.
            state.index += 1;
            // Only a single literal token can describe the count; any expression stays
            // unresolved so an active array reports it at its own source location.
            if state.index + 2 == close && state.tokens[state.index].kind == .NUMBER {
                counted, counted_ok := wgsl_parse_u32_literal(state.tokens[state.index]);
                if counted_ok && counted > 0 type.array_count = cast(s64) counted;
            }
        } else if state.index < close && state.tokens[state.index].text == ">" {
            type.is_runtime_array = true;
        } else {
            wgsl_parse_error(state, token, "an array type needs an element type and count");
            return type, false;
        }
        state.index = close;
        return type, true;
    }

    if close == open + 3 {
        if state.tokens[open + 1].text == "f32" {
            if type.name == "vec2" { type.name = "vec2f"; type.generic = false; }
            else if type.name == "vec3" { type.name = "vec3f"; type.generic = false; }
            else if type.name == "vec4" { type.name = "vec4f"; type.generic = false; }
            else if type.name == "mat4x4" { type.name = "mat4x4f"; type.generic = false; }
        } else if state.tokens[open + 1].text == "u32" {
            if type.name == "vec2" { type.name = "vec2u"; type.generic = false; }
            else if type.name == "vec3" { type.name = "vec3u"; type.generic = false; }
            else if type.name == "vec4" { type.name = "vec4u"; type.generic = false; }
        }
    }
    state.index = close;
    return type, true;
}

wgsl_parse_struct :: (state: *WGSL_Parse_State) -> bool {
    keyword := state.tokens[state.index];
    state.index += 1;
    if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
        return wgsl_parse_error(state, keyword, "expected a struct name");
    }
    name := state.tokens[state.index].text;
    if wgsl_decl_name_taken(state.shader, name) {
        return wgsl_parse_error(state, state.tokens[state.index], tprint("duplicate declaration '%'", name));
    }
    state.index += 1;

    decl := array_add(*state.shader._structs);
    decl.* = WGSL_Struct_Decl.{
        name = name, attributes = state.attributes, location = wgsl_token_location(state.shader, keyword),
    };
    state.attributes = [..] WGSL_Attribute.{};
    if state.index >= state.tokens.count || state.tokens[state.index].text != "{" {
        return wgsl_parse_error(state, keyword, "expected a struct body");
    }
    state.index += 1;

    while state.index < state.tokens.count && state.tokens[state.index].text != "}" {
        if state.tokens[state.index].text == "," {
            state.index += 1;
            continue;
        }
        field := array_add(*decl.fields);
        field.* = .{};
        if !wgsl_parse_attributes(state, *field.attributes) return false;
        if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
            return wgsl_parse_error(state, keyword, "expected a struct field name");
        }
        field.name = state.tokens[state.index].text;
        field.location = wgsl_token_location(state.shader, state.tokens[state.index]);
        for existing, existing_index: decl.fields {
            if existing_index + 1 < decl.fields.count && existing.name == field.name {
                return wgsl_parse_error(state, state.tokens[state.index], tprint("duplicate field '%' in struct '%'", field.name, name));
            }
        }
        state.index += 1;
        if state.index >= state.tokens.count || state.tokens[state.index].text != ":" {
            return wgsl_parse_error(state, keyword, tprint("expected ':' after field '%'", field.name));
        }
        state.index += 1;
        parsed, ok := wgsl_parse_type(state);
        if !ok return false;
        field.type = parsed;

        if state.index < state.tokens.count && state.tokens[state.index].text == "," state.index += 1;
        else if state.index >= state.tokens.count || state.tokens[state.index].text != "}" {
            return wgsl_parse_error(state, keyword, "expected ',' or '}' after a struct field");
        }
    }
    if state.index >= state.tokens.count return wgsl_parse_error(state, keyword, "unterminated struct body");
    state.index += 1;
    if state.index < state.tokens.count && state.tokens[state.index].text == ";" state.index += 1;
    return true;
}

wgsl_parse_resource :: (state: *WGSL_Parse_State) -> bool {
    keyword := state.tokens[state.index];
    state.index += 1;
    address_space: string;
    access: string;
    // Textures and samplers are `var name: T;` with no address space.
    if state.index < state.tokens.count && state.tokens[state.index].text == "<" {
        state.index += 1;
        if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
            return wgsl_parse_error(state, keyword, "expected a resource address space name");
        }
        address_space = state.tokens[state.index].text;
        state.index += 1;

        if state.index < state.tokens.count && state.tokens[state.index].text == "," {
            state.index += 1;
            if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
                return wgsl_parse_error(state, keyword, "expected a resource access mode");
            }
            access = state.tokens[state.index].text;
            state.index += 1;
        }
        if state.index >= state.tokens.count || state.tokens[state.index].text != ">" {
            return wgsl_parse_error(state, keyword, "expected '>' after the resource address space");
        }
        state.index += 1;
    }
    if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
        return wgsl_parse_error(state, keyword, "expected a resource name");
    }
    name := state.tokens[state.index].text;
    if wgsl_decl_name_taken(state.shader, name) {
        return wgsl_parse_error(state, state.tokens[state.index], tprint("duplicate declaration '%'", name));
    }
    state.index += 1;
    if state.index >= state.tokens.count || state.tokens[state.index].text != ":" {
        return wgsl_parse_error(state, keyword, "expected ':' after a resource name");
    }
    state.index += 1;
    parsed, ok := wgsl_parse_type(state);
    if !ok return false;
    decl := array_add(*state.shader._globals);
    decl.* = WGSL_Resource_Decl.{
        name = name, address_space = address_space, access = access, type = parsed, attributes = state.attributes,
        group = -1, binding = -1, location = wgsl_token_location(state.shader, keyword),
    };
    state.attributes = [..] WGSL_Attribute.{};
    decl.group, _ = wgsl_attr_value(decl.attributes, "group");
    decl.binding, _ = wgsl_attr_value(decl.attributes, "binding");
    while state.index < state.tokens.count && state.tokens[state.index].text != ";" state.index += 1;
    if state.index >= state.tokens.count return wgsl_parse_error(state, keyword, "expected ';' after a resource declaration");
    state.index += 1;
    return true;
}

wgsl_parse_function :: (state: *WGSL_Parse_State) -> bool {
    keyword := state.tokens[state.index];
    state.index += 1;
    if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
        return wgsl_parse_error(state, keyword, "expected a function name");
    }
    name := state.tokens[state.index].text;
    if wgsl_decl_name_taken(state.shader, name) {
        return wgsl_parse_error(state, state.tokens[state.index], tprint("duplicate declaration '%'", name));
    }
    state.index += 1;
    decl := array_add(*state.shader._functions);
    decl.* = WGSL_Function_Decl.{
        name = name, attributes = state.attributes, location = wgsl_token_location(state.shader, keyword),
    };
    state.attributes = [..] WGSL_Attribute.{};
    stage_count: s32;
    for attribute: decl.attributes {
        if attribute.name == "vertex" { decl.stage = .Vertex; stage_count += 1; }
        if attribute.name == "fragment" { decl.stage = .Fragment; stage_count += 1; }
        if attribute.name == "compute" { decl.stage = .Compute; stage_count += 1; }
    }
    if stage_count > 1 return wgsl_parse_error(state, keyword, "a function cannot have multiple stage annotations");
    if state.index >= state.tokens.count || state.tokens[state.index].text != "(" {
        return wgsl_parse_error(state, keyword, "expected a function parameter list");
    }
    state.index += 1;
    while state.index < state.tokens.count && state.tokens[state.index].text != ")" {
        if state.tokens[state.index].text == "," { state.index += 1; continue; }
        param := array_add(*decl.params);
        param.* = .{};
        if !wgsl_parse_attributes(state, *param.attributes) return false;
        if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
            return wgsl_parse_error(state, keyword, "expected a parameter name");
        }
        param.name = state.tokens[state.index].text;
        param.location = wgsl_token_location(state.shader, state.tokens[state.index]);
        state.index += 1;
        if state.index >= state.tokens.count || state.tokens[state.index].text != ":" {
            return wgsl_parse_error(state, keyword, "expected ':' after a parameter name");
        }
        state.index += 1;
        parsed, ok := wgsl_parse_type(state);
        if !ok return false;
        param.type = parsed;
        if state.index < state.tokens.count && state.tokens[state.index].text == "," state.index += 1;
        else if state.index >= state.tokens.count || state.tokens[state.index].text != ")" {
            return wgsl_parse_error(state, keyword, "expected ',' or ')' after a parameter");
        }
    }
    if state.index >= state.tokens.count return wgsl_parse_error(state, keyword, "unterminated function parameter list");
    state.index += 1;
    if state.index + 1 < state.tokens.count && state.tokens[state.index].text == "-" && state.tokens[state.index + 1].text == ">" {
        state.index += 2;
        if !wgsl_parse_attributes(state, *decl.result_attributes) return false;
        parsed, ok := wgsl_parse_type(state);
        if !ok return false;
        decl.result = parsed;
    }
    if state.index >= state.tokens.count || state.tokens[state.index].text != "{" {
        return wgsl_parse_error(state, keyword, "expected a function body");
    }
    decl.body_start = state.index;
    state.index = skip_balanced(state.tokens, state.index, "{", "}");
    if state.index <= decl.body_start || state.tokens[state.index - 1].text != "}" {
        return wgsl_parse_error(state, keyword, "unterminated function body");
    }
    decl.body_end = state.index;
    return true;
}
