/**
 * Arrays, which travel as numpy arrays do: an `.npy` file, whose header gives the dtype, shape and element order, then
 * the elements. An NDArray holds them in C order.
 */

/** The element types of a Pixeltable array. */
export type DType =
  | 'bool'
  | 'uint8'
  | 'uint16'
  | 'uint32'
  | 'uint64'
  | 'int8'
  | 'int16'
  | 'int32'
  | 'int64'
  | 'float16'
  | 'float32'
  | 'float64'
  | 'str';

/** How an array holds the elements of each dtype; a float16 array holds them as float32, which they convert to. */
export interface DTypeData {
  bool: Uint8Array;
  uint8: Uint8Array;
  uint16: Uint16Array;
  uint32: Uint32Array;
  uint64: BigUint64Array;
  int8: Int8Array;
  int16: Int16Array;
  int32: Int32Array;
  int64: BigInt64Array;
  float16: Float32Array;
  float32: Float32Array;
  float64: Float64Array;
  str: string[];
}

type NumericDType = Exclude<DType, 'str'>;

/** The numpy type code of each dtype, little-endian, and the size of an element in bytes. */
const DESCR: Readonly<Record<NumericDType, readonly [string, number]>> = {
  bool: ['|b1', 1],
  uint8: ['|u1', 1],
  uint16: ['<u2', 2],
  uint32: ['<u4', 4],
  uint64: ['<u8', 8],
  int8: ['|i1', 1],
  int16: ['<i2', 2],
  int32: ['<i4', 4],
  int64: ['<i8', 8],
  float16: ['<f2', 2],
  float32: ['<f4', 4],
  float64: ['<f8', 8],
};

type TypedArray =
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | BigUint64Array
  | Int8Array
  | Int16Array
  | Int32Array
  | BigInt64Array
  | Float32Array
  | Float64Array;

const ARRAY_TYPES: Readonly<Record<Exclude<NumericDType, 'float16'>, new (buffer: ArrayBuffer, offset: number, length: number) => TypedArray>> = {
  bool: Uint8Array,
  uint8: Uint8Array,
  uint16: Uint16Array,
  uint32: Uint32Array,
  uint64: BigUint64Array,
  int8: Int8Array,
  int16: Int16Array,
  int32: Int32Array,
  int64: BigInt64Array,
  float32: Float32Array,
  float64: Float64Array,
};

/** An n-dimensional array: its dtype, its shape, and its elements in C (row-major) order. */
export class NDArray<D extends DType = DType> {
  readonly dtype: D;
  readonly shape: readonly number[];
  readonly data: DTypeData[D];

  constructor(dtype: D, shape: readonly number[], data: DTypeData[D]) {
    const size = shape.reduce((a, b) => a * b, 1);
    if (data.length !== size) {
      throw new TypeError(`an array of shape (${shape.join(', ')}) has ${size} elements, not ${data.length}`);
    }
    this.dtype = dtype;
    this.shape = [...shape];
    this.data = data;
  }

  get size(): number {
    return this.data.length;
  }

  /** The elements as nested arrays, as numpy's `tolist()` gives them; a bool array's are booleans. */
  toList(): unknown {
    const at = (i: number): unknown => {
      const v = (this.data as ArrayLike<unknown>)[i];
      return this.dtype === 'bool' ? v !== 0 : v;
    };
    const build = (dim: number, offset: number): unknown => {
      if (dim === this.shape.length) {
        return at(offset);
      }
      const stride = this.shape.slice(dim + 1).reduce((a, b) => a * b, 1);
      return Array.from({ length: this.shape[dim]! }, (_, i) => build(dim + 1, offset + i * stride));
    };
    return build(0, 0);
  }

  /** The array as an `.npy` file. */
  toNpy(): Uint8Array {
    let descr: string;
    let body: Uint8Array;
    if (this.dtype === 'str') {
      const strings = this.data as string[];
      const width = Math.max(1, ...strings.map((s) => [...s].length));
      descr = `<U${width}`;
      body = new Uint8Array(strings.length * width * 4);
      const view = new DataView(body.buffer);
      strings.forEach((s, i) => [...s].forEach((c, j) => view.setUint32((i * width + j) * 4, c.codePointAt(0)!, true)));
    } else if (this.dtype === 'float16') {
      descr = DESCR.float16[0];
      const halves = Uint16Array.from(this.data as Float32Array, toHalf);
      body = new Uint8Array(halves.buffer);
    } else {
      descr = DESCR[this.dtype as NumericDType][0];
      const data = this.data as TypedArray;
      body = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    }
    const shape = this.shape.length === 1 ? `(${this.shape[0]},)` : `(${this.shape.join(', ')})`;
    let header = `{'descr': '${descr}', 'fortran_order': False, 'shape': ${shape}, }`;
    // the header ends with a newline, padded with spaces so that the data starts on a 64-byte boundary
    header += ' '.repeat(63 - ((10 + header.length) % 64)) + '\n';
    const out = new Uint8Array(10 + header.length + body.length);
    out.set([0x93, ...new TextEncoder().encode('NUMPY'), 1, 0]);
    new DataView(out.buffer).setUint16(8, header.length, true);
    out.set(new TextEncoder().encode(header), 10);
    out.set(body, 10 + header.length);
    return out;
  }

  /** The array in an `.npy` file. */
  static fromNpy(bytes: Uint8Array): NDArray {
    const magic = new TextDecoder().decode(bytes.subarray(1, 6));
    if (bytes[0] !== 0x93 || magic !== 'NUMPY') {
      throw new TypeError('not an .npy file');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const major = bytes[6]!;
    const headerLength = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
    const headerStart = major === 1 ? 10 : 12;
    const header = new TextDecoder().decode(bytes.subarray(headerStart, headerStart + headerLength));
    const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
    const fortran = /'fortran_order':\s*(True|False)/.exec(header)?.[1];
    const shapeText = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1];
    if (descr === undefined || fortran === undefined || shapeText === undefined) {
      throw new TypeError(`unreadable .npy header: ${header}`);
    }
    const shape = shapeText
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s !== '')
      .map(Number);
    const size = shape.reduce((a, b) => a * b, 1);
    // a copy, so that the elements are aligned for their typed array; a Buffer's slice() makes no copy
    const body = new Uint8Array(bytes.subarray(headerStart + headerLength));
    // np.save() writes an array that is contiguous only in Fortran order, such as a transposed one, in that order
    const ordered = <T extends ArrayLike<unknown>>(data: T): T => (fortran === 'True' ? cOrder(data, shape) : data);
    const unicode = /^[<|]U(\d+)$/.exec(descr);
    if (unicode !== null) {
      const width = Number(unicode[1]);
      const chars = new DataView(body.buffer);
      const strings = Array.from({ length: size }, (_, i) => {
        const codes = Array.from({ length: width }, (_, j) => chars.getUint32((i * width + j) * 4, true));
        // a string shorter than the width is padded with NULs, which numpy strips; it keeps a NUL inside the string
        let end = width;
        while (end > 0 && codes[end - 1] === 0) {
          end--;
        }
        return String.fromCodePoint(...codes.slice(0, end));
      });
      return new NDArray('str', shape, ordered(strings));
    }
    const dtype = (Object.keys(DESCR) as NumericDType[]).find((d) => DESCR[d][0] === descr || DESCR[d][0] === descr.replace('<', '|'));
    if (dtype === undefined) {
      throw new TypeError(`unsupported .npy dtype ${descr}`);
    }
    if (dtype === 'float16') {
      const halves = new Uint16Array(body.buffer, 0, size);
      return new NDArray('float16', shape, ordered(Float32Array.from(halves, fromHalf)));
    }
    return new NDArray(dtype, shape, ordered(new ARRAY_TYPES[dtype](body.buffer, 0, size)) as DTypeData[typeof dtype]);
  }
}

/** The elements of an array stored in Fortran order, in C order. */
function cOrder<T extends ArrayLike<unknown>>(data: T, shape: readonly number[]): T {
  const out = (
    Array.isArray(data) ? new Array(data.length) : new (data.constructor as new (n: number) => T)(data.length)
  ) as unknown as unknown[];
  // in Fortran order the first axis varies fastest
  const strides = shape.map((_, k) => shape.slice(0, k).reduce((a, b) => a * b, 1));
  const index = shape.map(() => 0);
  for (let c = 0; c < data.length; c++) {
    out[c] = data[index.reduce((offset, i, k) => offset + i * strides[k]!, 0)];
    // the next index in C order, in which the last axis varies fastest
    for (let k = shape.length - 1; k >= 0 && ++index[k]! === shape[k]; k--) {
      index[k] = 0;
    }
  }
  return out as unknown as T;
}

/** The dtype of each typed array. */
function typedArrayDType(data: TypedArray): NumericDType {
  if (data instanceof Float32Array) return 'float32';
  if (data instanceof Float64Array) return 'float64';
  if (data instanceof Int8Array) return 'int8';
  if (data instanceof Int16Array) return 'int16';
  if (data instanceof Int32Array) return 'int32';
  if (data instanceof BigInt64Array) return 'int64';
  if (data instanceof Uint16Array) return 'uint16';
  if (data instanceof Uint32Array) return 'uint32';
  if (data instanceof BigUint64Array) return 'uint64';
  return 'uint8';
}

export function isTypedArray(value: unknown): value is TypedArray {
  return ArrayBuffer.isView(value) && !(value instanceof DataView);
}

/**
 * An array of values: a typed array, which gives the dtype, or nested arrays of numbers, bigints, booleans or strings.
 * Numbers default to float64, or to int64 where every one is an integer.
 */
export function ndarray<D extends DType>(values: TypedArray | readonly unknown[], dtype?: D, shape?: readonly number[]): NDArray<D> {
  if (isTypedArray(values)) {
    const own = typedArrayDType(values);
    if (dtype !== undefined && dtype !== own) {
      return ndarray(Array.from(values as ArrayLike<number | bigint>), dtype, shape ?? [values.length]);
    }
    return new NDArray(own, shape ?? [values.length], values as DTypeData[NumericDType]) as NDArray<D>;
  }
  const dims: number[] = [];
  for (let level: unknown = values; Array.isArray(level); level = level[0]) {
    dims.push(level.length);
  }
  const flat = (values as unknown[]).flat(Infinity);
  const kind =
    dtype ??
    ((flat.every((v) => typeof v === 'boolean')
      ? 'bool'
      : flat.every((v) => typeof v === 'string')
        ? 'str'
        : flat.every((v) => typeof v === 'bigint' || Number.isInteger(v))
          ? 'int64'
          : 'float64') as D);
  const data = toData(kind, flat);
  return new NDArray(kind, shape ?? dims, data) as NDArray<D>;
}

function toData<D extends DType>(dtype: D, flat: readonly unknown[]): DTypeData[D] {
  if (dtype === 'str') {
    return flat.map(String) as DTypeData[D];
  }
  if (dtype === 'int64' || dtype === 'uint64') {
    const big = flat.map((v) => BigInt(v as number | bigint));
    return (dtype === 'int64' ? BigInt64Array.from(big) : BigUint64Array.from(big)) as DTypeData[D];
  }
  const numbers = flat.map((v) => (typeof v === 'boolean' ? Number(v) : Number(v as number)));
  const cls = dtype === 'float16' ? Float32Array : ARRAY_TYPES[dtype as Exclude<NumericDType, 'float16'>];
  return (cls as unknown as { from(a: number[]): TypedArray }).from(numbers) as DTypeData[D];
}

function fromHalf(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 0x1f;
  const fraction = h & 0x3ff;
  if (exponent === 0) {
    return sign * 2 ** -14 * (fraction / 1024);
  }
  if (exponent === 0x1f) {
    return fraction === 0 ? sign * Infinity : Number.NaN;
  }
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

function toHalf(value: number): number {
  const f32 = new Float32Array([value]);
  const bits = new Uint32Array(f32.buffer)[0]!;
  const sign = (bits >> 16) & 0x8000;
  const exponent = ((bits >> 23) & 0xff) - 127 + 15;
  const mantissa = bits & 0x7fffff;
  if (((bits >> 23) & 0xff) === 0xff) {
    return sign | 0x7c00 | (mantissa === 0 ? 0 : 0x200);
  }
  if (exponent >= 0x1f) {
    return sign | 0x7c00;
  }
  if (exponent <= 0) {
    if (exponent < -10) {
      return sign;
    }
    // a subnormal half: the significand, with its implicit leading bit, shifted to the half's scale
    return sign | roundShift(mantissa | 0x800000, 14 - exponent);
  }
  // rounding can carry into the exponent, which an addition propagates
  return sign | ((exponent << 10) + roundShift(mantissa, 13));
}

/** value / 2^shift, rounded to the nearest integer, and to the even one at a tie, as in IEEE 754 and numpy. */
function roundShift(value: number, shift: number): number {
  const quotient = value >> shift;
  const remainder = value & ((1 << shift) - 1);
  const half = 1 << (shift - 1);
  return remainder > half || (remainder === half && (quotient & 1) === 1) ? quotient + 1 : quotient;
}
