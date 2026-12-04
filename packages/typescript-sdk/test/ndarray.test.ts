// Arrays as numpy writes and reads them: each expected file below is what np.save() wrote for the same array.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { NDArray, ndarray } from '../src/ndarray.ts';

const bytes = (b64: string): Uint8Array => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));

// np.save() of each array
const NUMPY = {
  // [[1.5, 2], [3, 4]], float32
  float32:
    'k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsIDIpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAMA/AAAAQAAAQEAAAIBA',
  // [1, -2, 2**60 + 1], int64
  int64:
    'k05VTVBZAQB2AHsnZGVzY3InOiAnPGk4JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDMsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoBAAAAAAAAAP7/////////AQAAAAAAABA=',
  // [True, False]
  bool: 'k05VTVBZAQB2AHsnZGVzY3InOiAnfGIxJywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoBAA==',
  // ['ab', 'çd']
  str: 'k05VTVBZAQB2AHsnZGVzY3InOiAnPFUyJywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAphAAAAYgAAAOcAAABkAAAA',
  // [0.5, -2], float16
  float16:
    'k05VTVBZAQB2AHsnZGVzY3InOiAnPGYyJywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAOADA',
  // np.array(7, dtype=np.int32), of no dimensions
  scalar:
    'k05VTVBZAQB2AHsnZGVzY3InOiAnPGk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKCksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoHAAAA',
};

test('an array that numpy wrote reads back with its dtype, shape and elements', () => {
  const read = (b64: string) => {
    const a = NDArray.fromNpy(bytes(b64));
    return [a.dtype, a.shape, a.toList()];
  };
  assert.deepEqual(read(NUMPY.float32), ['float32', [2, 2], [[1.5, 2], [3, 4]]]);
  assert.deepEqual(read(NUMPY.int64), ['int64', [3], [1n, -2n, 2n ** 60n + 1n]]);
  assert.deepEqual(read(NUMPY.bool), ['bool', [2], [true, false]]);
  assert.deepEqual(read(NUMPY.str), ['str', [2], ['ab', 'çd']]);
  assert.deepEqual(read(NUMPY.float16), ['float16', [2], [0.5, -2]]);
  assert.deepEqual(read(NUMPY.scalar), ['int32', [], 7]);
});

test('an array written here is the file numpy writes', () => {
  assert.deepEqual(ndarray([[1.5, 2], [3, 4]], 'float32').toNpy(), bytes(NUMPY.float32));
  assert.deepEqual(ndarray([1, -2, 2n ** 60n + 1n], 'int64').toNpy(), bytes(NUMPY.int64));
  assert.deepEqual(ndarray([true, false]).toNpy(), bytes(NUMPY.bool));
  assert.deepEqual(ndarray(['ab', 'çd']).toNpy(), bytes(NUMPY.str));
  assert.deepEqual(ndarray([0.5, -2], 'float16').toNpy(), bytes(NUMPY.float16));
  assert.deepEqual(new NDArray('int32', [], new Int32Array([7])).toNpy(), bytes(NUMPY.scalar));
});

test('a typed array gives the dtype; numbers are int64 where all are integers, else float64', () => {
  assert.equal(ndarray(new Float32Array([1, 2])).dtype, 'float32');
  assert.equal(ndarray([1, 2]).dtype, 'int64');
  assert.equal(ndarray([1.5, 2]).dtype, 'float64');
  assert.deepEqual(ndarray([[1], [2]]).shape, [2, 1]);
  assert.deepEqual(ndarray(new Float32Array([1, 2]), 'float64').data, new Float64Array([1, 2]));
  assert.throws(() => new NDArray('float32', [2, 2], new Float32Array(3)), /shape \(2, 2\) has 4 elements, not 3/);
});
