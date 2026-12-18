require "net/http"
require "uri"
require "fileutils"
require "zlib"
require "digest"
require_relative "../cpu_array"

module Maurograd
  # Datasets for the examples, and minibatching.
  module Datasets
    # The MNIST handwritten digits: 60,000 training and 10,000 test images,
    # 28 x 28 grayscale, with their labels 0-9.
    #
    #   Maurograd::Datasets::MNIST.download            # once, into data/mnist/raw
    #   x, y = Maurograd::Datasets::MNIST.load(split: :train)
    module MNIST
      # Where the files are downloaded from, tried in order.
      MIRRORS = [
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "https://yann.lecun.com/exdb/mnist/", # Try HTTPS first
        "http://yann.lecun.com/exdb/mnist/"
      ].freeze

      # The four gzipped IDX files: training and test images and labels.
      FILES = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz"
      ].freeze

      # The MD5 checksum of each file, checked after downloading.
      MD5 = {
        "train-images-idx3-ubyte.gz" => "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "train-labels-idx1-ubyte.gz" => "d53e105ee54ea40749a09fcbcd1e9432",
        "t10k-images-idx3-ubyte.gz" => "9fb629c4189551a2d022fa330f9573f3",
        "t10k-labels-idx1-ubyte.gz" => "ec29112dd5afa0611ce80d1b7f02629c"
      }.freeze

      def self.fetch(dest_path:, urls:, expected_md5: nil,
        force: false, timeout: 30)
        # If it already exists and (if requested) the MD5 checks out, return right away.
        if !force && File.exist?(dest_path)
          if expected_md5
            got = Digest::MD5.file(dest_path).hexdigest
            return dest_path if got == expected_md5
            # MD5 mismatch: re-download below.
          else
            return dest_path
          end
        end

        FileUtils.mkdir_p(File.dirname(dest_path))
        tmp = dest_path + ".tmp"
        errors = []

        # Try each mirror/URL.
        Array(urls).each do |u|
          uri = u.is_a?(URI) ? u : URI.parse(u.to_s)
          begin
            File.open(tmp, "wb") do |f|
              Net::HTTP.start(
                uri.host,
                uri.port,
                use_ssl: uri.scheme == "https",
                open_timeout: timeout,
                read_timeout: timeout
              ) do |http|
                req = Net::HTTP::Get.new(uri)
                http.request(req) do |res|
                  unless res.is_a?(Net::HTTPSuccess)
                    raise "HTTP #{res.code} #{res.message} for #{uri}"
                  end
                  res.read_body { |chunk| f.write(chunk) }
                end
              end
            end

            if expected_md5
              got = Digest::MD5.file(tmp).hexdigest
              if got != expected_md5
                raise "MD5 mismatch for #{File.basename(dest_path)}: got #{got}, expected #{expected_md5}"
              end
            end

            FileUtils.mv(tmp, dest_path)
            return dest_path
          rescue => e
            errors << "#{uri} -> #{e.class}: #{e.message}"
            FileUtils.rm_f(tmp)
            next
          end
        end

        raise "All mirrors failed for #{dest_path}:\n" + errors.map { |x| "  - #{x}" }.join("\n")
      end
      private_class_method :fetch

      # Downloads and unzips the four files into root/mnist/raw, skipping
      # those already there.
      #
      # @param root [String] the data directory
      # @param force [Boolean] download again even if the files exist
      # @param verify_md5 [Boolean] check each download's checksum
      # @return [String] the directory of the raw files
      # @raise [RuntimeError] if every mirror fails for a file
      def self.download(root: "data", force: false, verify_md5: true)
        raw_dir = File.join(root, "mnist", "raw")
        FileUtils.mkdir_p(raw_dir)

        FILES.each do |gz_name|
          gz_path = File.join(raw_dir, gz_name)
          out_path = gz_path.sub(/\.gz\z/, "")

          next if !force && File.exist?(out_path)

          urls = MIRRORS.map { |base| URI.join(base, gz_name).to_s }
          expected = verify_md5 ? MD5[gz_name] : nil

          fetch(
            dest_path: gz_path,
            urls: urls,
            expected_md5: expected,
            force: force
          )

          gunzip(gz_path, out_path)
        end

        raw_dir
      end

      # Reads a split from the files #download wrote.
      #
      # @param root [String] the data directory
      # @param split [Symbol] :train or :test
      # @param normalize [Boolean] scale the pixels to [0, 1], or keep them in 0..255
      # @return [Array(Maurograd::CPU::Array, Maurograd::CPU::Array)] the
      #   images [N, 1, 28, 28], f32, and the labels [N], i32
      # @raise [ArgumentError] for an unknown split
      # @raise [RuntimeError] for a file that isn't in IDX format
      def self.load(root: "data", split: :train, normalize: true)
        raw_dir = File.join(root, "mnist", "raw")

        img_file, lbl_file =
          case split
          when :train
            ["train-images-idx3-ubyte", "train-labels-idx1-ubyte"]
          when :test
            ["t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]
          else
            raise ArgumentError, "split must be :train or :test"
          end

        x = read_idx_images(File.join(raw_dir, img_file)) # [N, 1, 28, 28], 0..255
        y = read_idx_labels(File.join(raw_dir, lbl_file)) # [N], class indices
        x /= 255.0 if normalize # [0, 1]
        [x, y]
      end

      # ------------------------------------------------------------

      def self.download_file(uri, dest_path)
        tmp = dest_path + ".tmp"
        File.open(tmp, "wb") do |f|
          Net::HTTP.start(uri.host, uri.port, use_ssl: uri.scheme == "https") do |http|
            req = Net::HTTP::Get.new(uri)
            http.request(req) do |res|
              raise "HTTP #{res.code} for #{uri}" unless res.is_a?(Net::HTTPSuccess)
              res.read_body { |chunk| f.write(chunk) }
            end
          end
        end
        FileUtils.mv(tmp, dest_path)
      end
      private_class_method :download_file

      def self.gunzip(gz_path, out_path)
        Zlib::GzipReader.open(gz_path) do |gz|
          File.open(out_path, "wb") { |f| IO.copy_stream(gz, f) }
        end
        out_path
      end
      private_class_method :gunzip

      # IDX format: big-endian integers in header.
      # Images: magic=2051, then n, rows, cols, then uint8 pixels.
      def self.read_idx_images(path)
        buf = File.binread(path)
        magic, n, rows, cols = buf[0, 16].unpack("N4")
        raise "Bad magic #{magic} in #{path}" unless magic == 2051
        # The pixels as float32 values, with a channel dimension for CNNs.
        CPU.from_binary(buf[16, n * rows * cols].unpack("C*").pack("e*"), :f32, [n, 1, rows, cols])
      end
      private_class_method :read_idx_images

      # Labels: magic=2049, then n, then uint8 labels.
      def self.read_idx_labels(path)
        buf = File.binread(path)
        magic, n = buf[0, 8].unpack("N2")
        raise "Bad magic #{magic} in #{path}" unless magic == 2049
        CPU.array(buf[8, n].bytes, :i32)
      end
      private_class_method :read_idx_labels
    end
  end
end
