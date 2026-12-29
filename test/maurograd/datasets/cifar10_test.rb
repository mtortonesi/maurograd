require "tmpdir"
require "fileutils"
require "rubygems/package"
require "zlib"
require "maurograd"

describe Maurograd::Datasets::CIFAR10 do
  let(:cifar) { Maurograd::Datasets::CIFAR10 }

  # A record: the label, then red, green and blue planes, each of one value.
  def record(label, *rgb) = ([label] + rgb.flat_map { |v| [v] * 1024 }).pack("C*")

  # The files' contents: each training file has one image, of label 0 to 4.
  def files
    train = (1..5).to_h { |i| ["data_batch_#{i}.bin", record(i - 1, i, 0, 255)] }
    train.merge("test_batch.bin" => record(9, 51, 102, 204) + record(7, 0, 0, 0))
  end

  def archive(path, contents)
    Zlib::GzipWriter.open(path) do |gz|
      Gem::Package::TarWriter.new(gz) do |tar|
        contents.each { |name, bytes| tar.add_file_simple("cifar-10-batches-bin/#{name}", 0o644, bytes.bytesize) { |io| io.write(bytes) } }
      end
    end
  end

  # A data directory with the archive, as if downloaded.
  def with_archive(contents)
    Dir.mktmpdir do |root|
      dir = File.join(root, "cifar10")
      FileUtils.mkdir_p(dir)
      archive(File.join(dir, "cifar-10-binary.tar.gz"), contents)
      yield root, dir
    end
  end

  it "extracts the archive and loads both splits" do
    with_archive(files.merge("readme.html" => "hello")) do |root, dir|
      expect(cifar.download(root: root, verify_md5: false)).to be == dir
      expect(Dir.children(dir).sort).to be == (files.keys + ["cifar-10-binary.tar.gz"]).sort

      x, y = cifar.load(root: root, split: :train, normalize: false)
      expect([x.shape, x.dtype, y.dtype]).to be == [[5, 3, 32, 32], :f32, :i32]
      expect(y.to_a).to be == [0, 1, 2, 3, 4]
      expect(x.to_a.map { |image| image.map { |plane| plane.flatten.uniq } }).to be == (1..5).map { |i| [[i], [0], [255]] }

      x, y = cifar.load(root: root, split: :test)
      expect(y.to_a).to be == [9, 7]
      expect(x.to_a[0].map { |plane| plane[31][31].round(6) }).to be == [0.2, 0.4, 0.8]
    end
  end

  it "keeps files that are already there" do
    with_archive(files) do |root, dir|
      cifar.download(root: root, verify_md5: false)
      FileUtils.rm(File.join(dir, "cifar-10-binary.tar.gz"))
      expect(cifar.download(root: root)).to be == dir
    end
  end

  it "reports missing files, wrong sizes and unknown splits" do
    with_archive(files.except("test_batch.bin")) do |root, dir|
      expect { cifar.download(root: root, verify_md5: false) }.to raise_exception(RuntimeError, message: be =~ /has no test_batch\.bin/)
      File.binwrite(File.join(dir, "test_batch.bin"), "short")
      expect { cifar.load(root: root, split: :test) }.to raise_exception(RuntimeError, message: be =~ /5 bytes/)
      expect { cifar.load(root: root, split: :validation) }.to raise_exception(ArgumentError, message: be =~ /:train or :test/)
    end
  end
end
