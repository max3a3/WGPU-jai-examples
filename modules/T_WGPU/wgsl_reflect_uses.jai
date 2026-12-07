// Selected-function call and resource-use collection. Local scopes and parameters mask globals;
// member selectors and comments never become resource references.
#scope_module

wgsl_collect_function_uses :: (tokens: [] WGSL_Token, function: WGSL_Function_Decl, calls: *[..] string, references: *[..] WGSL_Name_Use, shader: *WGSL_Reflection) {
    locals: [..] string;
    scopes: [..] s64;
    defer array_free(locals);
    defer array_free(scopes);
    for param: function.params wgsl_name_add_unique(*locals, param.name);
    pending_local: s64 = -1;
    pending_name: string;
    skip_name: s64 = -1;

    index := function.body_start;
    while index < function.body_end {
        if index == skip_name {
            skip_name = -1;
            index += 1;
            continue;
        }
        if index == pending_local {
            wgsl_name_add_unique(*locals, pending_name);
            pending_local = -1;
            index += 1;
            continue;
        }
        token := tokens[index];
        if token.text == "{" {
            array_add(*scopes, locals.count);
        } else if token.text == "}" {
            if scopes.count > 0 {
                restore := scopes[scopes.count - 1];
                array_resize(*scopes, scopes.count - 1);
                array_resize(*locals, restore);
            }
        } else if token.kind == .IDENT && (token.text == "let" || token.text == "var" || token.text == "const") {
            name_index := index + 1;
            if token.text == "var" && name_index < function.body_end && tokens[name_index].text == "<" {
                name_index = skip_balanced(tokens, name_index, "<", ">");
            }
            if name_index < function.body_end && tokens[name_index].kind == .IDENT {
                pending_name = tokens[name_index].text;
                skip_name = name_index;
                pending_local = name_index;
                while pending_local < function.body_end && tokens[pending_local].text != ";" pending_local += 1;
            }
        } else if token.kind == .IDENT {
            selector := index > function.body_start && tokens[index - 1].text == ".";
            if !selector && !wgsl_name_in(locals, token.text) {
                reference := WGSL_Name_Use.{ name = token.text, location = wgsl_token_location(shader, token) };
                array_add(references).* = reference;
                if index + 1 < function.body_end && tokens[index + 1].text == "(" wgsl_name_add_unique(calls, token.text);
            }
        }
        index += 1;
    }
}

wgsl_parse_u32_literal :: (token: WGSL_Token) -> value: u32, success: bool {
    if token.kind != .NUMBER || token.text.count == 0 return 0, false;
    base: u32 = 10;
    start: s64;
    if token.text.count > 2 && token.text[0] == #char "0" && token.text[1] == #char "x" {
        base = 16;
        start = 2;
    }
    if start == token.text.count return 0, false;

    result: u32;
    for index: start..token.text.count - 1 {
        digit: u32;
        character := token.text[index];
        if character >= #char "0" && character <= #char "9" digit = character - #char "0";
        else if base == 16 && character >= #char "a" && character <= #char "f" digit = character - #char "a" + 10;
        else if base == 16 && character >= #char "A" && character <= #char "F" digit = character - #char "A" + 10;
        else return 0, false;
        if result > (0xffff_ffff - digit) / base return 0, false;
        result = result * base + digit;
    }
    return result, true;
}
