// CPU-only WGSL reflection: owned source loading, release, and selected interface resolution.
#import "Extensions/Assets";

// Parses and indexes `source`, taking a deep copy. Entry selection is a separate step.
reflectWGSL :: (source: string) -> shader: WGSL_Reflection, success: bool {
    shader.source = copy_string(source);
    shader.file_count = 1;
    array_add(*shader.files, WGSL_Source_File.{
        path = copy_string("<memory>"), source = shader.source,
    });
    success, error := wgsl_index_shader(*shader);
    if !success {
        log_error("%", error);
        free(error);
        release(*shader);
        return .{}, false;
    }
    return shader, true;
}

// Loads ordered relative assets through the executable-relative asset convention. The combined
// source is exactly the file bytes separated by one newline; file source strings view that copy.
reflectWGSLFiles :: (paths: [] string) -> shader: WGSL_Reflection, success: bool {
    if paths.count == 0 {
        log_error("TypeGPU: reflectWGSLFiles needs at least one path");
        return .{}, false;
    }

    reads: [..] [] u8;
    offsets: [..] s64;
    builder: String_Builder;
    defer free_buffers(*builder);
    defer array_free(offsets);
    defer {
        index := reads.count;
        while index > 0 {
            index -= 1;
            array_free(reads[index]);
        }
        array_free(reads);
    }

    total: s64;
    for path, index: paths {
        bytes, found := load_asset(path);
        if !found {
            log_error("TypeGPU: could not read WGSL asset '%'", path);
            return .{}, false;
        }
        if bytes.count == 0 {
            array_free(bytes);
            log_error("TypeGPU: WGSL asset '%' is empty", path);
            return .{}, false;
        }
        array_add(*reads, bytes);
        array_add(*offsets, total);
        append(*builder, cast(string) bytes);
        total += bytes.count;
        if index + 1 < paths.count {
            append(*builder, "\n");
            total += 1;
        }
    }

    shader.source = builder_to_string(*builder);
    shader.file_count = paths.count;
    array_reserve(*shader.files, paths.count);
    for path, index: paths {
        array_add(*shader.files, WGSL_Source_File.{
            path = copy_string(path),
            source = WGSL_String.slice(shader.source, offsets[index], reads[index].count),
        });
    }

    success, error := wgsl_index_shader(*shader);
    if !success {
        log_error("%", error);
        free(error);
        release(*shader);
        return .{}, false;
    }
    return shader, true;
}

// Releases every owned array/string. Repeated release is safe.
release :: (shader: *WGSL_Reflection) {
    for file: shader.files free(file.path);
    array_free(shader.files);
    array_free(shader._file_starts);

    for decl: shader._structs {
        array_free(decl.attributes);
        for field: decl.fields array_free(field.attributes);
        array_free(decl.fields);
    }
    array_free(shader._structs);
    for decl: shader._aliases array_free(decl.attributes);
    array_free(shader._aliases);
    for decl: shader._globals array_free(decl.attributes);
    array_free(shader._globals);
    for decl: shader._functions {
        array_free(decl.attributes);
        array_free(decl.result_attributes);
        for param: decl.params array_free(param.attributes);
        array_free(decl.params);
        array_free(decl.calls);
        array_free(decl.references);
    }
    array_free(shader._functions);
    if shader.source.count free(shader.source);
    shader.* = .{};
}

reflectedBinding :: (shader: WGSL_Reflection, name: string) -> binding: WGSL_Reflected_Binding, found: bool {
    for index: 0..shader.binding_count - 1 {
        if shader.bindings[index].name == name return shader.bindings[index], true;
    }
    return .{}, false;
}

// Every module-scope resource declaration in source order, active or not. Names borrow the
// reflection. The caller frees the returned array.
wgslDeclaredBindings :: (shader: WGSL_Reflection) -> bindings: [..] WGSL_Declared_Binding {
    for resource: shader._globals {
        array_add(*bindings, WGSL_Declared_Binding.{
            name = resource.name,
            group = cast(u32) max(resource.group, 0),
            binding = cast(u32) max(resource.binding, 0),
            address_space = resource.address_space,
        });
    }

    return bindings;
}

// True when source declares a struct, alias, global or function with this name.
wgslDeclaresName :: (shader: WGSL_Reflection, name: string) -> bool {
    return wgsl_decl_name_taken(*shader, name);
}

// True when source has an entry point with this name and stage annotation.
wgslHasStageEntry :: (shader: WGSL_Reflection, name: string, stage: WGPUShaderStage) -> bool {
    for function: shader._functions {
        if function.name == name return function.stage == stage;
    }

    return false;
}

// Resolves both entry points and replaces any previous selection. A failed selection leaves empty
// outputs and retains the parse index, so another entry pair can be tried with the same shader.
// `allow_storage` opts into runtime `array<f32>`/`array<vec4f>` storage bindings for OGPU; the
// default keeps the uniform-only contract and diagnostics for existing callers.
selectWGSLInterfaces :: (shader: *WGSL_Reflection, vertex_entry: string, fragment_entry: string,
                         allow_storage := false) -> success: bool {
    wgsl_clear_selection(shader);
    success, error := wgsl_select_interfaces(shader, vertex_entry, fragment_entry, allow_storage);
    if !success {
        log_error("%", error);
        free(error);
        wgsl_clear_selection(shader);
        return false;
    }
    return true;
}

// Selects one `@compute` entry and its reachable bindings. Storage buffers are opt-in by default,
// since a compute module commonly reads or writes them; pass `false` for the uniform-only contract.
selectWGSLComputeInterfaces :: (shader: *WGSL_Reflection, entry: string,
                                allow_storage := true) -> success: bool {
    wgsl_clear_selection(shader);
    success, error := wgsl_select_compute_interfaces(shader, entry, allow_storage);
    if !success {
        log_error("%", error);
        free(error);
        wgsl_clear_selection(shader);
        return false;
    }
    return true;
}


#scope_module

wgsl_decl_name_taken :: (shader: *WGSL_Reflection, name: string) -> bool {
    for decl: shader._structs if decl.name == name return true;
    for decl: shader._aliases if decl.name == name return true;
    for decl: shader._globals if decl.name == name return true;
    for decl: shader._functions if decl.name == name return true;
    return false;
}

wgsl_parse_alias :: (state: *WGSL_Parse_State) -> bool {
    keyword := state.tokens[state.index];
    state.index += 1;
    if state.index >= state.tokens.count || state.tokens[state.index].kind != .IDENT {
        return wgsl_parse_error(state, keyword, "expected an alias name");
    }
    name := state.tokens[state.index].text;
    if wgsl_decl_name_taken(state.shader, name) {
        return wgsl_parse_error(state, state.tokens[state.index], tprint("duplicate declaration '%'", name));
    }
    state.index += 1;
    decl := array_add(*state.shader._aliases);
    decl.* = WGSL_Alias_Decl.{
        name = name, attributes = state.attributes, location = wgsl_token_location(state.shader, keyword),
    };
    state.attributes = [..] WGSL_Attribute.{};
    if state.index >= state.tokens.count || state.tokens[state.index].text != "=" {
        return wgsl_parse_error(state, keyword, "expected '=' in alias declaration");
    }
    state.index += 1;
    parsed, ok := wgsl_parse_type(state);
    if !ok return false;
    decl.type = parsed;
    if state.index >= state.tokens.count || state.tokens[state.index].text != ";" {
        return wgsl_parse_error(state, keyword, "expected ';' after alias declaration");
    }
    state.index += 1;
    return true;
}
