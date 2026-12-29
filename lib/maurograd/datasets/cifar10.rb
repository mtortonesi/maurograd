require "fileutils"
require "rubygems/package"
require "zlib"
require_relative "../cpu_array"
require_relative "download"

module Maurograd
  module Datasets
    # CIFAR-10: 50,000 training and 10,000 test images, 32 x 32 in color,
    # of ten kinds of animals and vehicles.
    #
    #   Maurograd::Datasets::CIFAR10.download       # once, 170 MB, into data/cifar10
    #   x, y = Maurograd::Datasets::CIFAR10.load(split: :train)
    module CIFAR10
      # Where the archive is downloaded from (its "binary version").
      URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"

      # The archive's MD5 checksum, checked after downloading.
      MD5 = "c32a1d4ab5d03f1284b67883e8d87530"

      # The classes' names, in the order of their labels.
      CLASSES = %w[airplane automobile bird cat deer dog frog horse ship truck].freeze

      # The mean of each channel (red, green, blue) over the training
      # images, scaled to [0, 1].
      MEAN = [0.4914, 0.4822, 0.4465].freeze

      # The standard deviation of each channel, likewise.
      STD = [0.2470, 0.2435, 0.2616].freeze

      # The files of each split.
      FILES = {
        train: (1..5).map { |i| "data_batch_#{i}.bin" },
        test: ["test_batch.bin"]
      }.freeze
      private_constant :FILES

      # The bytes of an image: 3 channels of 32 rows of 32 pixels.
      IMAGE = 3 * 32 * 32
      private_constant :IMAGE

      # Downloads the archive into root/cifar10 and extracts its images,
      # unless they are there already.
      #
      # @param root [String] the data directory
      # @param force [Boolean] download again even if the files exist
      # @param verify_md5 [Boolean] check the download's checksum
      # @return [String] the directory of the files
      # @raise [RuntimeError] if the download fails
      def self.download(root: "data", force: false, verify_md5: true)
        dir = File.join(root, "cifar10")
        names = FILES.values.flatten
        return dir if !force && names.all? { |name| File.exist?(File.join(dir, name)) }

        archive = Download.fetch(dest_path: File.join(dir, File.basename(URL)), urls: [URL],
          expected_md5: verify_md5 ? MD5 : nil, force: force)
        extract(archive, names, dir)
        dir
      end

      # Reads a split from the files #download wrote.
      #
      # @param root [String] the data directory
      # @param split [Symbol] :train or :test
      # @param normalize [Boolean] scale the pixels to [0, 1], or keep them in 0..255
      # @return [Array(Maurograd::CPU::Array, Maurograd::CPU::Array)] the
      #   images [N, 3, 32, 32], f32, and the labels [N], i32
      # @raise [ArgumentError] for an unknown split
      # @raise [RuntimeError] for a file of the wrong size
      def self.load(root: "data", split: :train, normalize: true)
        files = FILES.fetch(split) { raise ArgumentError, "split must be :train or :test" }
        pixels = String.new(encoding: Encoding::BINARY)
        labels = []
        files.each do |name|
          # Records of one byte, the label, and an image's.
          bytes = File.binread(File.join(root, "cifar10", name))
          raise "#{name} has #{bytes.bytesize} bytes, not records of #{IMAGE + 1}" unless (bytes.bytesize % (IMAGE + 1)).zero?

          0.step(bytes.bytesize - 1, IMAGE + 1) do |start|
            labels << bytes.getbyte(start)
            pixels << bytes.byteslice(start + 1, IMAGE).unpack("C*").pack("e*")
          end
        end
        x = CPU.from_binary(pixels, :f32, [labels.size, 3, 32, 32])
        x /= 255.0 if normalize
        [x, CPU.array(labels, :i32)]
      end

      # Writes the files called names in a .tar.gz into dir.
      def self.extract(archive, names, dir)
        missing = names.dup
        Zlib::GzipReader.open(archive) do |gz|
          Gem::Package::TarReader.new(gz).each do |entry|
            next unless entry.file? && missing.delete(name = File.basename(entry.full_name))

            # Under another name until complete.
            path = File.join(dir, name)
            File.open("#{path}.tmp", "wb") { |f| IO.copy_stream(entry, f) }
            FileUtils.mv("#{path}.tmp", path)
          end
        end
        raise "#{archive} has no #{missing.join(", ")}" if missing.any?
      end
      private_class_method :extract
    end
  end
end
