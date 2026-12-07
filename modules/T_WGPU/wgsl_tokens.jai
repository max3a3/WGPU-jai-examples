// WGSL tokenization and identifier helpers shared by the compute-source scanner.
WGSL_String :: #import "String";

#scope_module

WGSL_Token_Kind :: enum {
    IDENT;
    NUMBER;
    PUNCT;
}

WGSL_Token :: struct {
    kind: WGSL_Token_Kind;
    text: string;
    line: s32;
    column: s32;
}

wgsl_name_in :: (names: [] string, name: string) -> bool {
    for existing: names {
        if existing == name return true;
    }

    return false;
}

wgsl_name_add_unique :: (names: *[..] string, name: string) {
    if !wgsl_name_in(names.*, name) array_add(names, name);
}

// Skips a balanced group starting at `index`, returning the index after its closing token.
skip_balanced :: (tokens: [] WGSL_Token, index: s64, open: string, close: string) -> s64 {
    depth: s32;

    while index < tokens.count {
        token := tokens[index];

        if token.text == open depth += 1;
        else if token.text == close {
            depth -= 1;
            if depth == 0 return index + 1;
        }

        index += 1;
    }

    return index;
}

wgsl_error :: (token: WGSL_Token, message: string) -> string {
    return sprint("TypeGPU: % at line %, column %", message, token.line, token.column);
}

// Splits the source into identifiers, numbers and single-character punctuation, skipping comments.
scan_wgsl_tokens :: (source: string) -> tokens: [..] WGSL_Token, success: bool, error: string {
    index: s64;
    line: s32 = 1;
    column: s32 = 1;

    while index < source.count {
        character := source[index];

        if character == #char "\n" {
            line += 1;
            column = 1;
            index += 1;
            continue;
        }

        if wgsl_space(character) {
            index += 1;
            column += 1;
            continue;
        }

        if character == #char "/" && index + 1 < source.count && source[index + 1] == #char "/" {
            while index < source.count && source[index] != #char "\n" {
                index += 1;
                column += 1;
            }
            continue;
        }

        if character == #char "/" && index + 1 < source.count && source[index + 1] == #char "*" {
            start_line := line;
            depth: s32 = 1;
            index += 2;
            column += 2;

            while index < source.count && depth > 0 {
                if source[index] == #char "\n" {
                    line += 1;
                    column = 1;
                    index += 1;
                    continue;
                }

                if source[index] == #char "/" && index + 1 < source.count && source[index + 1] == #char "*" {
                    depth += 1;
                    index += 2;
                    column += 2;
                    continue;
                }

                if source[index] == #char "*" && index + 1 < source.count && source[index + 1] == #char "/" {
                    depth -= 1;
                    index += 2;
                    column += 2;
                    continue;
                }

                index += 1;
                column += 1;
            }

            if depth > 0 {
                array_reset(*tokens);
                error = sprint("TypeGPU: unterminated block comment at line %", start_line);
                return tokens, false, error;
            }

            continue;
        }

        if wgsl_ident_start(character) {
            start := index;
            start_column := column;

            while index < source.count && wgsl_ident_continue(source[index]) {
                index += 1;
                column += 1;
            }

            array_add(*tokens, WGSL_Token.{ kind = .IDENT, text = WGSL_String.slice(source, start, index - start), line = line, column = start_column });
            continue;
        }

        if wgsl_digit(character) {
            start := index;
            start_column := column;

            while index < source.count && (wgsl_ident_continue(source[index]) || source[index] == #char ".") {
                index += 1;
                column += 1;
            }

            array_add(*tokens, WGSL_Token.{ kind = .NUMBER, text = WGSL_String.slice(source, start, index - start), line = line, column = start_column });
            continue;
        }

        array_add(*tokens, WGSL_Token.{ kind = .PUNCT, text = WGSL_String.slice(source, index, 1), line = line, column = column });
        index += 1;
        column += 1;
    }

    return tokens, true, "";
}

wgsl_ident_start :: (character: u8) -> bool {
    return (character >= #char "a" && character <= #char "z") ||
           (character >= #char "A" && character <= #char "Z") ||
           character == #char "_";
}

wgsl_ident_continue :: (character: u8) -> bool {
    return wgsl_ident_start(character) || wgsl_digit(character);
}

wgsl_digit :: (character: u8) -> bool {
    return character >= #char "0" && character <= #char "9";
}

wgsl_space :: (character: u8) -> bool {
    return character == #char " " || character == #char "\t" || character == #char "\r" || character == #char "\n";
}
