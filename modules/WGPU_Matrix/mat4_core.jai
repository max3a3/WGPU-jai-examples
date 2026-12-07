// 4x4 matrices, storage and algebra.
//
// `values` is column-major: element (row r, column c) is `values[c * 4 + r]`. This is exactly the
// order WGSL reads a `mat4x4f` from 16 floats and the order wgpu-matrix uses for its Float32Array,
// so a matrix can be uploaded to a uniform without transposing. The last column, `values[12..14]`,
// holds the translation.
//
// Every function returns its result. The upstream optional destination argument is not needed in
// Jai, where a 64-byte value result is cheap; `name(m, dst)` becomes `dst = name(m)`.

Mat4 :: struct {
    values: [16] float;
}

IDENTITY :: Mat4.{
    values = float.[
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    ],
};

identity :: () -> Mat4 {
    return IDENTITY;
}

copy :: (m: Mat4) -> Mat4 {
    return m;
}

clone :: (m: Mat4) -> Mat4 {
    return m;
}

equals :: (a, b: Mat4) -> bool {
    for 0..15 {
        if a.values[it] != b.values[it] return false;
    }

    return true;
}

equalsApproximately :: (a, b: Mat4, epsilon := 0.000001) -> bool {
    for 0..15 {
        if abs(a.values[it] - b.values[it]) >= epsilon return false;
    }

    return true;
}

add :: (a, b: Mat4) -> Mat4 {
    out: Mat4;

    for 0..15 out.values[it] = a.values[it] + b.values[it];

    return out;
}

negate :: (m: Mat4) -> Mat4 {
    out: Mat4;

    for 0..15 out.values[it] = -m.values[it];

    return out;
}

multiplyScalar :: (m: Mat4, s: float) -> Mat4 {
    out: Mat4;

    for 0..15 out.values[it] = m.values[it] * s;

    return out;
}

mulScalar :: (m: Mat4, s: float) -> Mat4 {
    return multiplyScalar(m, s);
}

// a * b, applying b first to a column vector. Both operands may be the same matrix.
multiply :: (a, b: Mat4) -> Mat4 {
    out: Mat4;

    for column: 0..3 {
        for row: 0..3 {
            sum: float;

            for k: 0..3 sum += a.values[k * 4 + row] * b.values[column * 4 + k];

            out.values[column * 4 + row] = sum;
        }
    }

    return out;
}

mul :: (a, b: Mat4) -> Mat4 {
    return multiply(a, b);
}

// `a * b` applies `b` first to a column vector, like `multiply`.
operator * :: (a, b: Mat4) -> Mat4 {
    return multiply(a, b);
}

// A matrix times a column vector: `out[row] = sum(m[row][k] * v[k])`, with the documented
// column-major indexing. The w component is transformed like the rest; `Vector4.xyz` then holds a
// point when `v.w` is 1.
operator * :: (m: Mat4, v: Vector4) -> Vector4 {
    out: Vector4;

    for row: 0..3 {
        out.component[row] = m.values[row] * v.x + m.values[4 + row] * v.y +
                             m.values[8 + row] * v.z + m.values[12 + row] * v.w;
    }

    return out;
}

transpose :: (m: Mat4) -> Mat4 {
    out: Mat4;

    for row: 0..3 {
        for column: 0..3 out.values[column * 4 + row] = m.values[row * 4 + column];
    }

    return out;
}

determinant :: (m: Mat4) -> float {
    a := m.values;
    m00 := a[0];  m01 := a[1];  m02 := a[2];  m03 := a[3];
    m10 := a[4];  m11 := a[5];  m12 := a[6];  m13 := a[7];
    m20 := a[8];  m21 := a[9];  m22 := a[10]; m23 := a[11];
    m30 := a[12]; m31 := a[13]; m32 := a[14]; m33 := a[15];

    tmp0  := m22 * m33;
    tmp1  := m32 * m23;
    tmp2  := m12 * m33;
    tmp3  := m32 * m13;
    tmp4  := m12 * m23;
    tmp5  := m22 * m13;
    tmp6  := m02 * m33;
    tmp7  := m32 * m03;
    tmp8  := m02 * m23;
    tmp9  := m22 * m03;
    tmp10 := m02 * m13;
    tmp11 := m12 * m03;

    t0 := (tmp0 * m11 + tmp3 * m21 + tmp4 * m31) - (tmp1 * m11 + tmp2 * m21 + tmp5 * m31);
    t1 := (tmp1 * m01 + tmp6 * m21 + tmp9 * m31) - (tmp0 * m01 + tmp7 * m21 + tmp8 * m31);
    t2 := (tmp2 * m01 + tmp7 * m11 + tmp10 * m31) - (tmp3 * m01 + tmp6 * m11 + tmp11 * m31);
    t3 := (tmp5 * m01 + tmp8 * m11 + tmp11 * m21) - (tmp4 * m01 + tmp9 * m11 + tmp10 * m21);

    return m00 * t0 + m10 * t1 + m20 * t2 + m30 * t3;
}

// The inverse by cofactor expansion, as in wgpu-matrix. A singular matrix yields NaNs or
// infinities rather than a failure result.
inverse :: (m: Mat4) -> Mat4 {
    a := m.values;
    m00 := a[0];  m01 := a[1];  m02 := a[2];  m03 := a[3];
    m10 := a[4];  m11 := a[5];  m12 := a[6];  m13 := a[7];
    m20 := a[8];  m21 := a[9];  m22 := a[10]; m23 := a[11];
    m30 := a[12]; m31 := a[13]; m32 := a[14]; m33 := a[15];

    tmp0  := m22 * m33;
    tmp1  := m32 * m23;
    tmp2  := m12 * m33;
    tmp3  := m32 * m13;
    tmp4  := m12 * m23;
    tmp5  := m22 * m13;
    tmp6  := m02 * m33;
    tmp7  := m32 * m03;
    tmp8  := m02 * m23;
    tmp9  := m22 * m03;
    tmp10 := m02 * m13;
    tmp11 := m12 * m03;
    tmp12 := m20 * m31;
    tmp13 := m30 * m21;
    tmp14 := m10 * m31;
    tmp15 := m30 * m11;
    tmp16 := m10 * m21;
    tmp17 := m20 * m11;
    tmp18 := m00 * m31;
    tmp19 := m30 * m01;
    tmp20 := m00 * m21;
    tmp21 := m20 * m01;
    tmp22 := m00 * m11;
    tmp23 := m10 * m01;

    t0 := (tmp0 * m11 + tmp3 * m21 + tmp4 * m31) - (tmp1 * m11 + tmp2 * m21 + tmp5 * m31);
    t1 := (tmp1 * m01 + tmp6 * m21 + tmp9 * m31) - (tmp0 * m01 + tmp7 * m21 + tmp8 * m31);
    t2 := (tmp2 * m01 + tmp7 * m11 + tmp10 * m31) - (tmp3 * m01 + tmp6 * m11 + tmp11 * m31);
    t3 := (tmp5 * m01 + tmp8 * m11 + tmp11 * m21) - (tmp4 * m01 + tmp9 * m11 + tmp10 * m21);

    d := 1.0 / (m00 * t0 + m10 * t1 + m20 * t2 + m30 * t3);

    out: Mat4;
    out.values[0]  = d * t0;
    out.values[1]  = d * t1;
    out.values[2]  = d * t2;
    out.values[3]  = d * t3;
    out.values[4]  = d * ((tmp1 * m10 + tmp2 * m20 + tmp5 * m30) - (tmp0 * m10 + tmp3 * m20 + tmp4 * m30));
    out.values[5]  = d * ((tmp0 * m00 + tmp7 * m20 + tmp8 * m30) - (tmp1 * m00 + tmp6 * m20 + tmp9 * m30));
    out.values[6]  = d * ((tmp3 * m00 + tmp6 * m10 + tmp11 * m30) - (tmp2 * m00 + tmp7 * m10 + tmp10 * m30));
    out.values[7]  = d * ((tmp4 * m00 + tmp9 * m10 + tmp10 * m20) - (tmp5 * m00 + tmp8 * m10 + tmp11 * m20));
    out.values[8]  = d * ((tmp12 * m13 + tmp15 * m23 + tmp16 * m33) - (tmp13 * m13 + tmp14 * m23 + tmp17 * m33));
    out.values[9]  = d * ((tmp13 * m03 + tmp18 * m23 + tmp21 * m33) - (tmp12 * m03 + tmp19 * m23 + tmp20 * m33));
    out.values[10] = d * ((tmp14 * m03 + tmp19 * m13 + tmp22 * m33) - (tmp15 * m03 + tmp18 * m13 + tmp23 * m33));
    out.values[11] = d * ((tmp17 * m03 + tmp20 * m13 + tmp23 * m23) - (tmp16 * m03 + tmp21 * m13 + tmp22 * m23));
    out.values[12] = d * ((tmp14 * m22 + tmp17 * m32 + tmp13 * m12) - (tmp16 * m32 + tmp12 * m12 + tmp15 * m22));
    out.values[13] = d * ((tmp20 * m32 + tmp12 * m02 + tmp19 * m22) - (tmp18 * m22 + tmp21 * m32 + tmp13 * m02));
    out.values[14] = d * ((tmp18 * m12 + tmp23 * m32 + tmp15 * m02) - (tmp22 * m32 + tmp14 * m02 + tmp19 * m12));
    out.values[15] = d * ((tmp22 * m22 + tmp16 * m02 + tmp21 * m12) - (tmp20 * m12 + tmp23 * m22 + tmp17 * m02));

    return out;
}

invert :: (m: Mat4) -> Mat4 {
    return inverse(m);
}
