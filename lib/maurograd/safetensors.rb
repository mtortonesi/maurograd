require "json"
require_relative "cpu_array"

module Maurograd
  # Reads and writes the safetensors format, the common file format for
  # model weights (https://github.com/huggingface/safetensors): files saved
  # here can be loaded by Python's safetensors package, and the other way
  # round.
  #
  #   Maurograd::SafeTensors.save(model.state_dict, "lenet.safetensors")
  #   model.load_state_dict(Maurograd::SafeTensors.load("lenet.safetensors"))
  #
  # The format is deliberately simple, and can't run code when loaded
  # (unlike Ruby's Marshal or Python's pickle), so loading a file from
  # someone else is safe:
  #
  #   8 bytes      N, the header size (unsigned 64-bit, little-endian)
  #   N bytes      a JSON header: for each tensor, its dtype, shape and the
  #                byte range of its data, e.g.
  #                {"weights": {"dtype": "F32", "shape": [2, 3],
  #                             "data_offsets": [0, 24]}, ...}
  #   the rest     the tensors' raw bytes, row-major, little-endian
  module SafeTensors
    # The safetensors dtype of each CPU array dtype.
    DTYPES = {f32: "F32", f64: "F64", i32: "I32"}.freeze

    # The other integer dtypes load as i32 arrays: their String#unpack
    # directive and size in bytes. Values outside the i32 range raise.
    WIDENED = {
      "I8" => ["c*", 1], "U8" => ["C*", 1], "I16" => ["s<*", 2], "U16" => ["S<*", 2],
      "U32" => ["L<*", 4], "I64" => ["q<*", 8], "U64" => ["Q<*", 8]
    }.freeze

    # Larger headers are refused when loading, so that a corrupt or hostile
    # file can't make us allocate gigabytes for one.
    MAX_HEADER_BYTES = 100 * 1024 * 1024

    class << self
      # Writes `tensors`, a Hash from names to arrays (CPU arrays, Tensors,
      # Ruby Arrays, or Numo arrays when Numo is loaded) to `path`, as F32,
      # F64 or I32. `metadata` is an optional Hash of strings, stored in
      # the header.
      #
      # @param tensors [Hash{String, Symbol => Maurograd::CPU::Array, Tensor, Array, Numo::NArray}]
      # @param path [String]
      # @param metadata [Hash, nil] stored as strings
      # @return [String] path
      # @raise [ArgumentError] for an array whose dtype safetensors doesn't have
      # @raise [NotImplementedError] on a big-endian machine
      def save(tensors, path, metadata: nil)
        check_little_endian!
        header = {}
        blobs = []
        offset = 0
        tensors.each do |name, value|
          array = host_array(value)
          dtype = DTYPES.fetch(array.dtype)
          bytes = array.to_binary
          header[name.to_s] = {"dtype" => dtype, "shape" => array.shape, "data_offsets" => [offset, offset + bytes.bytesize]}
          blobs << bytes
          offset += bytes.bytesize
        end
        header["__metadata__"] = metadata.to_h { |k, v| [k.to_s, v.to_s] } if metadata

        json = JSON.generate(header)
        json += " " * (-json.bytesize % 8) # pad so the data starts 8-byte aligned
        File.open(path, "wb") do |f|
          f.write([json.bytesize].pack("Q<"), json)
          blobs.each { |b| f.write(b) }
        end
        path
      end

      # Reads a safetensors file into a Hash from names to CPU arrays: F32
      # and F64 tensors as :f32 and :f64, integer ones (I8 to I64, U8 to
      # U64) as :i32.
      #
      # @param path [String]
      # @return [Hash{String => Maurograd::CPU::Array}]
      # @raise [ArgumentError] if the file is malformed
      # @raise [NotImplementedError] on a big-endian machine
      def load(path)
        check_little_endian!
        File.open(path, "rb") do |f|
          size_bytes = f.read(8)
          raise ArgumentError, "#{path}: too short to be a safetensors file" unless size_bytes&.bytesize == 8

          n = size_bytes.unpack1("Q<")
          raise ArgumentError, "#{path}: header size #{n} is not plausible" if n > MAX_HEADER_BYTES || n > f.size - 8

          header = JSON.parse(f.read(n))
          raise ArgumentError, "#{path}: the header is not a JSON object" unless header.is_a?(Hash)

          header.delete("__metadata__")
          data = f.read || ""
          header.to_h { |name, info| [name, decode(path, name, info, data)] }
        end
      rescue JSON::ParserError => e
        raise ArgumentError, "#{path}: the header is not valid JSON (#{e.message})"
      end

      private

      def decode(path, name, info, data)
        dtype = info["dtype"]
        dtype_size = (DTYPES.key(dtype) && ((dtype == "F64") ? 8 : 4)) || WIDENED.dig(dtype, 1) or
          raise ArgumentError, "#{path}: #{name} has dtype #{dtype.inspect}, which Maurograd doesn't load"
        shape = info["shape"]
        unless shape.is_a?(Array) && shape.all? { |d| d.is_a?(Integer) && d >= 0 }
          raise ArgumentError, "#{path}: #{name} has an invalid shape #{shape.inspect}"
        end

        from, to = info["data_offsets"]
        expected = shape.reduce(1, :*) * dtype_size
        unless from.is_a?(Integer) && to.is_a?(Integer) && from >= 0 && to <= data.bytesize && to - from == expected
          raise ArgumentError, "#{path}: #{name}'s data offsets #{info["data_offsets"].inspect} don't fit its shape or the file"
        end

        bytes = data.byteslice(from, expected)
        return CPU.from_binary(bytes, DTYPES.key(dtype), shape) if DTYPES.key(dtype)

        values = bytes.unpack(WIDENED.fetch(dtype)[0])
        bad = values.find { |v| v < -(2**31) || v >= 2**31 }
        raise ArgumentError, "#{path}: #{name} has the value #{bad}, out of the i32 range" if bad

        CPU.reshape(CPU.array(values, :i32), shape)
      end

      def host_array(value)
        value = value.to_host if value.is_a?(Tensor)
        CPU.host(value)
      end

      # CPU arrays are in the machine's byte order, and the
      # format is little-endian, as are x86 and ARM machines.
      def check_little_endian!
        raise NotImplementedError, "safetensors I/O needs a little-endian machine" unless [1].pack("L") == [1].pack("L<")
      end
    end
  end
end
