#![cfg(feature = "stop")]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use enough::AsStopReason;
use how_far_along::{Outcome, Phase, PulseTree, Total, Unstoppable};
use zenrav1e::prelude::*;
use zenrav1e::{PlanError, SharedPulse, StopReason};

fn deterministic_frame(
  ctx: &Context<u8>, width: usize, height: usize,
) -> Frame<u8> {
  let mut frame = ctx.new_frame();
  for (y, row) in frame.planes[0]
    .mut_slice(Default::default())
    .rows_iter_mut()
    .take(height)
    .enumerate()
  {
    for (x, value) in row[..width].iter_mut().enumerate() {
      *value = ((x * 17 + y * 31 + x * y * 7) % 256) as u8;
    }
  }
  frame
}

fn noise_config(width: usize, height: usize, bottomup: bool) -> EncoderConfig {
  let mut speed = SpeedSettings::from_preset(10);
  speed.partition.encode_bottomup = bottomup;
  speed.partition.partition_range =
    PartitionRange::new(BlockSize::BLOCK_4X4, BlockSize::BLOCK_4X4);
  EncoderConfig {
    width,
    height,
    chroma_sampling: ChromaSampling::Cs400,
    still_picture: true,
    low_latency: true,
    speed_settings: speed,
    ..Default::default()
  }
}

fn encode_once(
  config: EncoderConfig, pulse: Option<how_far_along::SharedPulse>,
) -> Result<Vec<u8>, EncoderStatus> {
  let width = config.width;
  let height = config.height;
  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(config)
    .with_threads(1)
    .new_context()
    .unwrap();
  if let Some(pulse) = pulse {
    ctx.set_pulse(pulse);
  }
  let frame = deterministic_frame(&ctx, width, height);
  ctx.send_frame(frame).unwrap();
  ctx.flush();
  loop {
    match ctx.receive_packet() {
      Ok(packet) => return Ok(packet.data),
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => return Err(err),
    }
  }
}

type PacketsAndProgress = (Vec<Vec<u8>>, Vec<(u64, u64)>);

fn encode_stream(
  mut config: EncoderConfig, pulse: Option<how_far_along::SharedPulse>,
  frame_count: usize, observer: &how_far_along::Observer,
) -> Result<PacketsAndProgress, EncoderStatus> {
  config.still_picture = false;
  let width = config.width;
  let height = config.height;
  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(config)
    .with_threads(1)
    .new_context()
    .unwrap();
  if let Some(pulse) = pulse {
    ctx.set_pulse(pulse);
  }
  for n in 0..frame_count {
    let mut frame = deterministic_frame(&ctx, width, height);
    // Make successive reference frames differ without disturbing the small,
    // deterministic matrix shape.
    if n != 0 {
      frame.planes[0]
        .mut_slice(Default::default())
        .rows_iter_mut()
        .next()
        .unwrap()[0] = (n * 37) as u8;
    }
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();
  let mut packets = Vec::new();
  let mut progress = Vec::new();
  loop {
    match ctx.receive_packet() {
      Ok(packet) => {
        progress.push((packet.input_frameno, observer.snapshot().completed));
        packets.push(packet.data);
      }
      Err(EncoderStatus::Encoded) => continue,
      Err(EncoderStatus::LimitReached) => break,
      Err(err) => return Err(err),
    }
  }
  Ok((packets, progress))
}

fn video_config(width: usize, height: usize, bottomup: bool) -> EncoderConfig {
  let mut config = noise_config(width, height, bottomup);
  config.still_picture = false;
  config
}

fn unhex(hex: &str) -> Vec<u8> {
  assert_eq!(hex.len() % 2, 0);
  (0..hex.len())
    .step_by(2)
    .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
    .collect()
}

// `origin/master` (`203b6fc5`) output for the exact 64x64 input/config below.
// The Pulse wiring is observational only: installing a live reporting pulse must
// not perturb one bit of the emitted AV1 stream.
const BASELINE_HEX: &str = concat!(
  "12000a061fd57ffca44032de10659635800040002020000000000001860411dd98595506df7519a002b5f5c091a6269a",
  "998044cc45b6b94211648859059057d067536310b5d398c8a81eb4ffc8d90821fdf10efc8e6e0e3f93c31b5dd124e81d",
  "eeaa09bf8f0d3cf33e27c2c57a807f55c3f661ab887c8ee61521b30be5086f45f060e55a99ed2a2dd5eebdc305f0b76c",
  "a4fb130fa9902192a9ac88af391d8c464ee5db4dca3d1ea2d0a8e9b111003d2eaa2ab25681a3eba9ba251e25a893ee52",
  "e4355116a55e11dd6a7face094cdda68a9c861bb9c57393b58c421186297ec335b4ddaec13a3c17eead2b0b6f2f85640",
  "d9f30236facbaf1d09fa7f24c90bb18d09ede747f4bfc23abc24fb72079b04526114fde2f1562b4c80a3663da6602925",
  "181b86191da4a0f085bfc464e1e7738d5df1cdd1347c1069b37c2e5820b274b861d915166f725bc4901c0a85805cfa71",
  "038206d381969fb8bfc616fa473543fee4f185af5a20222e5005209b1884a9ded875af8886b0ae2a600375b8fb611c1a",
  "d76026880146c597ffbe43e94a272d34d759840d1800684416745881d69e37ed668a0cb06d50fe0e1093ce8162966ce8",
  "210ee23a8237e2ce9c433b954f2d959b053679c7dd5f1d8c46864e86c9ebd56e965ad6c78d1708819c9a3bdfb149b1c1",
  "4396dcfbdf07c5a78224dc8a520e630034a81cb2566c47cf26dfe54833b94c42ea7de6adf72c04feef464a9bf73a5f14",
  "67e047d9166c673bc92874058c02b93099b2b05dcfff33c20983c6c716eac0d39ebff625a0bd7c70f24be7482a8b23a9",
  "0f84235b0d7f0786e26fe4189b370be456ca7f26d113c2e8a171127eb5f3e6fabae5f67cfad238602696841400f15ece",
  "87eae772b9fbcbcad22d4d7081793875ddfbdb082b00a999135a0bdded6bd1a65584806f210083431a0fb607960f2c61",
  "c5935c2efee61e5087c0a9ac606bd095e4e3b0797362df6d2874be9ebd7b8bf79182bc61132b9d435f82035db990b461",
  "123e5659f209aeebead0386089a4fd95bbaf2d51be4c7f14168c18122a1d29947f3f94bb90b4f76f08c13e20ead50e15",
  "c8310656a5cdd27ccb66124ee2e5695ac20db27b7b52ad16c9d652a06236de95883f3265d3a7a4ee9a9a1d1fad065394",
  "753194f0ca17b49887f2515cbfe467eb8c19c2408fa4bf8569274a4d0860fb1dfb34c3336a25863d3970bc6fca9afaf2",
  "53bec2f8b8abf39bf64fe203cf3d8bf2516cae6f7af2901ba111ea78879dbee5e163832eb68e599850e17ffb9bf1050d",
  "c172d09ce24a1b3cb1d6c7405219e041acbff3373e4ea65d22344f5911e5b714a8040e7a7fa91f29d5019698b4cc904a",
  "d806fc000770051ffab9fb0bf8adbe394e423c4e6dc9cbe9e31b2a1c3ccf67a90c2c53d4bcc78fa94cf16da82d694ee5",
  "413849ffc4b0716a10c9a5d16036c4a5a005bd76ca32f63d61576cbd3d997e294efb144873972a08a46bdce598fcc3a2",
  "111fceb5677ec053a7e85db990bfdba5f0a7d55c6e7f4b61fa998c9398f87ea61d731a85ac420ff8eb79ed6a7e482ba7",
  "3c33dde28d449b3cdf276276e0f4c1bb6f13909c9a33be56d56dcae0498fed2a3325e92c76fcce7d494616d46a6954dc",
  "6f731d78190c430c23b0d2d3665ab137eebcbd319e7417d99a2abbbc7cdbfb33e3ef55ba052d9333477798c9c47e618c",
  "200973bde2e91da6f98763426ede5c9d45e8e3d5a1f4b61494c4da42c468d4bfabbfa86a1fc3f78267f747c90f590c8d",
  "b289f7480417c378c0e78ff6524eb9f398e092d7e1d78da7761d5d3c3defc86779d944a80be409bc27c25d2fb317734e",
  "5d8851eca6922aa90fe45d00e62c05eef27f072576bc906e5cb4ea41e018e6377fec9840be6b5b079a0c145a925e60fb",
  "bc2cadc48d382cd851f70f8b0341ffa8edef4b7b4c9104e1334f9d149037d34641727e2640438c3b377e6f76f959d8d9",
  "f0dcc959887939b45d168936d6e5019be487ad439de9be06c44872cfb5d3dd552f8f1f0968798410c3da210345221f73",
  "34954900eb1a37dc9892996c07934fc13ad6a0e0152b510fb4b896cc69eb210165d846bfd924aa485bae6b0c4738b4a9",
  "5b644d5477218ba4fc4dd69bcf2f922d3f1dcfa2380c2ce3c3d55031d27b07a444e534cb0a85f08b45e7431134514935",
  "d378745c15ac3ec65d2fbcd94fcd9ef8cd8aca5066730c0607ac50900c8d8b4fb451f20cbd536f3ffeee54cd6700ae5e",
  "6deba893166822f6278f5a400806a241da1ac5b376f1a0f6e4b4e2dec46eb17caed6dea53ba05c75e634f328078647a4",
  "76ec14c2da0e7994359905e58e21bcdf387ae1cc861dccf72d9f25c28b92deac047f0bb3b3120a857eb0c8f6f20baa79",
  "f4d3298ab210a26c57fdabe5bb321f0ca177e35e4894cda2832fc63fe10defa7f60beabb074b65db3bfdad2476f61be3",
  "c2e475e250737597253a3d1c800488c473567275d8876b328b4c0c60fd747b2c2489f7389af361b2ce06311f2326d06f",
  "351eb6c3d39917a1ea5bdcb554191a736161ab2422625ad8b584a158a35a81d8feee0e798e7e9a8cecd452f5ef0cac55",
  "e63da09d939ea1d00048811afe3c1cee0c29dbbfc791a724b7be2a2af108efb0965315bdc2f87d5fe5e932cdf551976b",
  "819d0fd10b434228a8275c1178132712b0509cb3047f31b4bada828597f1dce193ca9b0297317b0c473a50d5679acfd7",
  "b08572b005645da8ee77e4f5ea23a8ff30d8c2a2a8ba15684f7cd9ba7577f8a0930eb28666a850e9c7a91d44e1a1165b",
  "ea7b5304d0072a02ee953936340ed4424bc91984771ac1e25475e254ea435a32877e7d15991377c65005c88cd4ac48b7",
  "23f2069c1a6e373f8df1bc7cb8c3bd89f3c22fc89b316276c31a7ed9a8445e687319751eb3b874eb2e682b33350a0237",
  "b808811286a6fdbd1a21ab9997bf680cee0a4f5b280c35e8de634e122df81f13f7a2d9d122af38127310f58619542c32",
  "37fcd596eb674b710bc70d10012bc8e2a405ed9d299ed8a804428aa67bb5d38fb09815e5697be922127710"
);

#[test]
fn pulse_counts_each_superblock() {
  let tree =
    PulseTree::new(Phase::new("encode_128", Total::Unknown), Unstoppable);
  let observer = tree.observer();
  let shared = how_far_along::Pulse::share(&tree).unwrap();
  encode_once(noise_config(128, 128, true), Some(shared))
    .expect("uncancelled encode");
  tree.finish(Outcome::Succeeded).unwrap();

  let snapshot = observer.snapshot();
  // 128x128 is a 2x2 superblock grid; the fifth unit is the packaging tail.
  // Stream progress is one caller-owned leaf with a revisable estimate rather
  // than a child re-split for every frame.
  assert_eq!(snapshot.total, Total::Estimated(5));
  assert_eq!(snapshot.completed, 5);
  assert!(snapshot.children.is_empty());
}

#[test]
fn reporting_pulse_preserves_bitexact_output() {
  let tree = PulseTree::new(Phase::new("encode", Total::Unknown), Unstoppable);
  let observer = tree.observer();
  let shared = how_far_along::Pulse::share(&tree).unwrap();
  let packet = encode_once(noise_config(64, 64, true), Some(shared))
    .expect("uncancelled encode");

  assert_eq!(packet, unhex(BASELINE_HEX));
  tree.finish(Outcome::Succeeded).unwrap();

  let snapshot = observer.snapshot();
  assert_eq!(snapshot.fraction(), Some(1.0));
  assert!(snapshot.children.is_empty());
  assert_eq!(snapshot.total, Total::Estimated(2));
  assert_eq!(snapshot.completed, 2);
}

struct FireAtPoll(std::sync::Arc<FireAtPollState>);

struct FireAtPollState {
  started: Instant,
  fire_at: u64,
  polls: AtomicU64,
  fired_nanos: AtomicU64,
}

impl FireAtPoll {
  fn new(fire_at: u64) -> (Self, std::sync::Arc<FireAtPollState>) {
    let state = std::sync::Arc::new(FireAtPollState {
      started: Instant::now(),
      fire_at,
      polls: AtomicU64::new(0),
      fired_nanos: AtomicU64::new(0),
    });
    (Self(state.clone()), state)
  }
}

impl enough::Stop for FireAtPoll {
  fn check(&self) -> Result<(), enough::StopReason> {
    let poll = self.0.polls.fetch_add(1, Ordering::AcqRel) + 1;
    if poll < self.0.fire_at {
      return Ok(());
    }
    let elapsed = self.0.started.elapsed();
    let nanos = elapsed.as_nanos().min(u128::from(u64::MAX - 1)) as u64 + 1;
    let _ = self.0.fired_nanos.compare_exchange(
      0,
      nanos,
      Ordering::AcqRel,
      Ordering::Acquire,
    );
    Err(enough::StopReason::Cancelled)
  }
}

#[test]
fn pulse_cancellation_latency_is_bounded() {
  for bottomup in [false, true] {
    let (stop, state) = FireAtPoll::new(20);
    let tree =
      PulseTree::new(Phase::new("cancelled_encode", Total::Unknown), stop);
    let shared = how_far_along::Pulse::share(&tree).unwrap();
    let result = encode_once(noise_config(64, 64, bottomup), Some(shared));
    assert_eq!(result, Err(EncoderStatus::Cancelled), "bottomup={bottomup}");

    let fired = state.fired_nanos.load(Ordering::Acquire);
    assert!(fired != 0, "stop must fire during the encode");
    let latency = state.started.elapsed() - Duration::from_nanos(fired - 1);
    assert!(
      latency <= Duration::from_millis(20),
      "cancellation latency {latency:?} exceeded 20 ms (bottomup={bottomup})"
    );
    tree.finish(Outcome::Cancelled).unwrap();
  }
}

#[test]
fn pulse_progress_advances_on_every_frame_in_multi_frame_stream() {
  let tree =
    PulseTree::new(Phase::new("encode_three", Total::Unknown), Unstoppable);
  let observer = tree.observer();
  let shared = how_far_along::Pulse::share(&tree).unwrap();
  let (packets, progress) =
    encode_stream(video_config(64, 64, true), Some(shared), 3, &observer)
      .expect("uncancelled three-frame encode");

  assert_eq!(packets.len(), 3);
  assert_eq!(progress.len(), 3);
  for pair in progress.windows(2) {
    let [before, after] = pair else { unreachable!() };
    assert!(
      after.1 > before.1,
      "progress did not advance on output frame {}: {progress:?}",
      after.0
    );
  }
  tree.finish(Outcome::Succeeded).unwrap();

  // Three 64x64 output encodes reserve two units each: one superblock plus
  // the packaging tail. The stream leaf remains exact at the end even though
  // its total is an estimate while the stream length is unknown.
  let snapshot = observer.snapshot();
  assert_eq!(snapshot.total, Total::Estimated(6));
  assert_eq!(snapshot.completed, 6);
  assert_eq!(snapshot.fraction(), Some(1.0));
}

#[test]
fn pulse_progress_survives_rate_control_trials_on_every_output_frame() {
  let tree = PulseTree::new(
    Phase::new("encode_rate_controlled", Total::Unknown),
    Unstoppable,
  );
  let observer = tree.observer();
  let shared = how_far_along::Pulse::share(&tree).unwrap();
  let mut config = video_config(64, 64, true);
  config.bitrate = 100_000;
  let (packets, progress) = encode_stream(config, Some(shared), 3, &observer)
    .expect("uncancelled positive-bitrate encode");

  assert_eq!(packets.len(), 3);
  assert_eq!(progress.len(), 3);
  for pair in progress.windows(2) {
    let [before, after] = pair else { unreachable!() };
    assert!(
      after.1 > before.1,
      "progress did not advance on rate-controlled output frame {}: {progress:?}",
      after.0
    );
  }
  tree.finish(Outcome::Succeeded).unwrap();

  let snapshot = observer.snapshot();
  let Total::Estimated(total) = snapshot.total else {
    panic!("stream pulse must retain a revisable estimated total");
  };
  assert!(
    total > 6,
    "positive-bitrate first-use rate-control trial encodes must be counted too: {snapshot:?}"
  );
  assert_eq!(
    snapshot.completed, total,
    "every trial and output encode must report all of its reserved units"
  );
  assert_eq!(snapshot.fraction(), Some(1.0));
}

fn low_latency_video_config(
  width: usize, height: usize, bottomup: bool,
) -> EncoderConfig {
  let mut config = video_config(width, height, bottomup);
  config.speed_settings.rdo_lookahead_frames = 1;
  config.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  config
}

fn send_indexed_frame(
  ctx: &mut Context<u8>, width: usize, height: usize, frame_index: usize,
) {
  let mut frame = deterministic_frame(ctx, width, height);
  if frame_index != 0 {
    frame.planes[0]
      .mut_slice(Default::default())
      .rows_iter_mut()
      .next()
      .unwrap()[0] = (frame_index * 37) as u8;
  }
  ctx.send_frame(frame).unwrap();
}

fn drain_available_packets(ctx: &mut Context<u8>) -> Vec<Packet<u8>> {
  let mut packets = Vec::new();
  loop {
    match ctx.receive_packet() {
      Ok(packet) => packets.push(packet),
      Err(EncoderStatus::Encoded) => continue,
      Err(EncoderStatus::NeedMoreData) | Err(EncoderStatus::LimitReached) => {
        return packets;
      }
      Err(err) => panic!("unexpected encode status: {err:?}"),
    }
  }
}

#[test]
fn share_pulse_reports_progress_and_completes() {
  let tree =
    PulseTree::new(Phase::new("share_encode", Total::Unknown), Unstoppable);
  let observer = tree.observer();
  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(noise_config(64, 64, true))
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx.share_pulse(&tree).unwrap();

  let frame = deterministic_frame(&ctx, 64, 64);
  ctx.send_frame(frame).unwrap();
  ctx.flush();
  let packet = loop {
    match ctx.receive_packet() {
      Ok(packet) => break packet.data,
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => panic!("unexpected encode status: {err:?}"),
    }
  };
  assert_eq!(packet, unhex(BASELINE_HEX));
  tree.finish(Outcome::Succeeded).unwrap();

  let snapshot = observer.snapshot();
  assert_eq!(snapshot.total, Total::Estimated(2));
  assert_eq!(snapshot.completed, 2);
  assert_eq!(snapshot.fraction(), Some(1.0));
}

#[test]
fn share_pulse_not_shareable_preserves_existing_control() {
  let (stop, state) = FireAtPoll::new(1);
  let tree =
    PulseTree::new(Phase::new("preserved_pulse", Total::Unknown), stop);
  let shared = how_far_along::Pulse::share(&tree).unwrap();

  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(noise_config(64, 64, true))
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx.set_pulse(shared);

  let borrowed = how_far::StopOnly::borrowed(&Unstoppable);
  assert_eq!(ctx.share_pulse(&borrowed), Err(PlanError::NotShareable));

  let frame = deterministic_frame(&ctx, 64, 64);
  ctx.send_frame(frame).unwrap();
  ctx.flush();
  let result = loop {
    match ctx.receive_packet() {
      Ok(packet) => break Ok(packet.data),
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => break Err(err),
    }
  };
  assert_eq!(result, Err(EncoderStatus::Cancelled));
  assert!(state.polls.load(Ordering::Acquire) >= 1);
  tree.finish(Outcome::Cancelled).unwrap();
}

#[test]
fn reinstalling_same_shared_pulse_preserves_cumulative_progress() {
  let tree = PulseTree::new(
    Phase::new("reinstall_same_pulse", Total::Unknown),
    Unstoppable,
  );
  let observer = tree.observer();
  let shared = how_far_along::Pulse::share(&tree).unwrap();

  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(low_latency_video_config(64, 64, true))
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx.set_pulse(shared.clone());

  let mut sent = 0usize;
  let mut emitted = 0usize;
  while emitted == 0 {
    send_indexed_frame(&mut ctx, 64, 64, sent);
    sent += 1;
    emitted += drain_available_packets(&mut ctx).len();
    assert!(sent < 16, "encoder must emit a packet during streaming");
  }
  let after_first = observer.snapshot();
  assert_eq!(after_first.total, Total::Estimated(2 * emitted as u64));
  assert_eq!(after_first.completed, 2 * emitted as u64);

  // Reinstalling a clone of the same SharedPulse must keep cumulative
  // planning rather than resetting the encoder-side denominator so later
  // frames do not overwrite the leaf total back down.
  ctx.set_pulse(shared);
  send_indexed_frame(&mut ctx, 64, 64, sent);
  sent += 1;
  ctx.flush();
  emitted += drain_available_packets(&mut ctx).len();
  assert_eq!(emitted, sent);

  tree.finish(Outcome::Succeeded).unwrap();
  let final_snapshot = observer.snapshot();
  assert_eq!(final_snapshot.total, Total::Estimated(2 * sent as u64));
  assert_eq!(final_snapshot.completed, 2 * sent as u64);
  assert_eq!(final_snapshot.fraction(), Some(1.0));
}

#[test]
fn share_pulse_and_set_pulse_replacement_reset_denominator_across_encodes() {
  let first_tree =
    PulseTree::new(Phase::new("first_pulse", Total::Unknown), Unstoppable);
  let first_observer = first_tree.observer();
  let second_tree =
    PulseTree::new(Phase::new("second_pulse", Total::Unknown), Unstoppable);
  let second_observer = second_tree.observer();

  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(low_latency_video_config(64, 64, true))
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx.share_pulse(&first_tree).unwrap();

  let mut sent = 0usize;
  let mut emitted = 0usize;
  while emitted == 0 {
    send_indexed_frame(&mut ctx, 64, 64, sent);
    sent += 1;
    emitted += drain_available_packets(&mut ctx).len();
    assert!(sent < 16, "encoder must emit a packet during streaming");
  }

  // Replacing via share_pulse must reset EncodeProgress just like set_pulse so
  // the new leaf's estimated total starts at its own units rather than
  // carrying forward `first_tree`'s planned total.
  ctx.share_pulse(&second_tree).unwrap();
  send_indexed_frame(&mut ctx, 64, 64, sent);
  sent += 1;
  ctx.flush();
  emitted += drain_available_packets(&mut ctx).len();
  assert_eq!(emitted, sent);

  first_tree.finish(Outcome::Succeeded).unwrap();
  second_tree.finish(Outcome::Succeeded).unwrap();

  let first_snapshot = first_observer.snapshot();
  let Total::Estimated(first_total) = first_snapshot.total else {
    panic!("first leaf must retain an estimated total: {first_snapshot:?}");
  };
  assert!(first_total >= 2);
  assert_eq!(first_snapshot.completed, first_total);

  let second_snapshot = second_observer.snapshot();
  let Total::Estimated(second_total) = second_snapshot.total else {
    panic!("second leaf must retain an estimated total: {second_snapshot:?}");
  };
  assert!(second_total >= 2);
  assert_eq!(second_snapshot.completed, second_total);
  assert_eq!(second_snapshot.fraction(), Some(1.0));
  assert_eq!(first_total + second_total, 2 * sent as u64);
}

#[test]
fn shared_pulse_default_clears_control_and_is_bitexact() {
  let (stop, state) = FireAtPoll::new(1);
  let tree = PulseTree::new(Phase::new("to_clear", Total::Unknown), stop);
  let observer = tree.observer();
  let shared = how_far_along::Pulse::share(&tree).unwrap();

  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(noise_config(64, 64, true))
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx.set_pulse(shared);
  ctx.set_pulse(SharedPulse::default());

  let frame = deterministic_frame(&ctx, 64, 64);
  ctx.send_frame(frame).unwrap();
  ctx.flush();
  let packet = loop {
    match ctx.receive_packet() {
      Ok(packet) => break packet.data,
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => panic!("cleared pulse must not cancel: {err:?}"),
    }
  };
  assert_eq!(packet, unhex(BASELINE_HEX));
  assert_eq!(state.polls.load(Ordering::Acquire), 0);
  assert_eq!(observer.snapshot().completed, 0);
  tree.finish(Outcome::Succeeded).unwrap();
}

#[test]
fn set_stop_and_set_pulse_replace_each_other() {
  // set_stop followed by set_pulse replaces the stop token.
  let (stop, stop_state) = FireAtPoll::new(1);
  let tree = PulseTree::new(
    Phase::new("pulse_after_stop", Total::Unknown),
    Unstoppable,
  );
  let observer = tree.observer();
  let shared = how_far_along::Pulse::share(&tree).unwrap();

  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(noise_config(64, 64, true))
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx.set_stop(Arc::new(stop));
  ctx.set_pulse(shared);

  let frame = deterministic_frame(&ctx, 64, 64);
  ctx.send_frame(frame).unwrap();
  ctx.flush();
  let packet = loop {
    match ctx.receive_packet() {
      Ok(packet) => break packet.data,
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => panic!("replaced stop must not fire: {err:?}"),
    }
  };
  assert_eq!(packet, unhex(BASELINE_HEX));
  assert_eq!(stop_state.polls.load(Ordering::Acquire), 0);
  tree.finish(Outcome::Succeeded).unwrap();
  assert_eq!(observer.snapshot().completed, 2);

  // set_pulse followed by set_stop replaces the pulse with the stop token.
  let prior_tree = PulseTree::new(
    Phase::new("replaced_by_stop", Total::Unknown),
    Unstoppable,
  );
  let prior_observer = prior_tree.observer();
  let prior_shared = how_far_along::Pulse::share(&prior_tree).unwrap();
  let (stop2, stop2_state) = FireAtPoll::new(1);

  let mut ctx2: Context<u8> = Config::new()
    .with_encoder_config(noise_config(64, 64, true))
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx2.set_pulse(prior_shared);
  ctx2.set_stop(Arc::new(stop2));

  let frame2 = deterministic_frame(&ctx2, 64, 64);
  ctx2.send_frame(frame2).unwrap();
  ctx2.flush();
  let result = loop {
    match ctx2.receive_packet() {
      Ok(packet) => break Ok(packet.data),
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => break Err(err),
    }
  };
  assert_eq!(result, Err(EncoderStatus::Cancelled));
  assert!(stop2_state.polls.load(Ordering::Acquire) >= 1);
  assert_eq!(prior_observer.snapshot().completed, 0);
  prior_tree.finish(Outcome::Succeeded).unwrap();
}

#[test]
fn multi_tile_multi_thread_pulse_reports_all_superblocks() {
  let mut config = noise_config(128, 128, true);
  config.tiles = 4;

  let tree = PulseTree::new(
    Phase::new("multi_tile_thread", Total::Unknown),
    Unstoppable,
  );
  let observer = tree.observer();
  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(config)
    .with_threads(2)
    .new_context()
    .unwrap();
  ctx.share_pulse(&tree).unwrap();

  let frame = deterministic_frame(&ctx, 128, 128);
  ctx.send_frame(frame).unwrap();
  ctx.flush();
  loop {
    match ctx.receive_packet() {
      Ok(_) => break,
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => panic!("unexpected multi-tile encode error: {err:?}"),
    }
  }
  tree.finish(Outcome::Succeeded).unwrap();

  let snapshot = observer.snapshot();
  assert_eq!(snapshot.total, Total::Estimated(5));
  assert_eq!(snapshot.completed, 5);
  assert_eq!(snapshot.fraction(), Some(1.0));
}

struct TimedOutStop;

impl enough::Stop for TimedOutStop {
  fn check(&self) -> Result<(), StopReason> {
    Err(StopReason::TimedOut)
  }
}

#[test]
fn encoder_status_as_stop_reason_and_timed_out_mapping() {
  assert_eq!(
    EncoderStatus::Cancelled.as_stop_reason(),
    Some(StopReason::Cancelled)
  );
  assert_eq!(EncoderStatus::Encoded.as_stop_reason(), None);
  assert_eq!(EncoderStatus::LimitReached.as_stop_reason(), None);
  assert_eq!(EncoderStatus::Failure.as_stop_reason(), None);

  let tree =
    PulseTree::new(Phase::new("timed_out", Total::Unknown), TimedOutStop);
  let shared = how_far_along::Pulse::share(&tree).unwrap();
  let err = encode_once(noise_config(64, 64, true), Some(shared))
    .expect_err("TimedOut stop must abort encode");
  assert_eq!(err, EncoderStatus::Cancelled);
  assert_eq!(err.as_stop_reason(), Some(StopReason::Cancelled));
  tree.finish(Outcome::Cancelled).unwrap();
}

#[test]
fn set_pulse_updates_already_queued_lookahead_frames() {
  // Use B-frame reordering (`low_latency = false`) with lookahead > 1 so
  // frames are queued into `frame_data` before `receive_packet` encodes them.
  let mut config = video_config(64, 64, true);
  config.low_latency = false;
  config.speed_settings.rdo_lookahead_frames = 2;
  config.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;

  // Case 1: Start unstoppable, queue multiple frames so lookahead populates
  // `frame_data` (and encode one packet so lookahead is definitely active),
  // then install a cancelling pulse (`TimedOut` / `Cancelled`) via
  // `set_pulse`. The very next queued frame must fail with `Cancelled`.
  let initial_tree = PulseTree::new(
    Phase::new("initial_unstoppable", Total::Unknown),
    Unstoppable,
  );
  let mut ctx: Context<u8> = Config::new()
    .with_encoder_config(config.clone())
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx.set_pulse(how_far_along::Pulse::share(&initial_tree).unwrap());

  for idx in 0..4 {
    send_indexed_frame(&mut ctx, 64, 64, idx);
  }
  ctx.flush();

  // Drain until the first packet (keyframe) is emitted, ensuring subsequent
  // reordered/lookahead frames are already queued in `frame_data`.
  let first_packet = loop {
    match ctx.receive_packet() {
      Ok(packet) => break packet,
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => panic!("unexpected initial status: {err:?}"),
    }
  };
  assert_eq!(first_packet.input_frameno, 0);

  // Install a cancelled (`TimedOut`) pulse while frames remain queued.
  let cancel_tree =
    PulseTree::new(Phase::new("late_timed_out", Total::Unknown), TimedOutStop);
  ctx.set_pulse(how_far_along::Pulse::share(&cancel_tree).unwrap());

  let next_result = loop {
    match ctx.receive_packet() {
      Ok(packet) => break Ok(packet),
      Err(EncoderStatus::Encoded) => continue,
      Err(err) => break Err(err),
    }
  };
  assert_eq!(
    next_result.as_ref().map(|p| p.input_frameno),
    Err(&EncoderStatus::Cancelled),
    "queued lookahead frame must observe newly installed cancelled pulse"
  );
  assert_eq!(
    next_result.unwrap_err().as_stop_reason(),
    Some(StopReason::Cancelled)
  );
  initial_tree.finish(Outcome::Succeeded).unwrap();
  cancel_tree.finish(Outcome::Cancelled).unwrap();

  // Case 2: Start with a cancelled pulse so lookahead queues frames bound to
  // it, then clear via `SharedPulse::default()`. All queued frames must encode.
  let (stop, stop_state) = FireAtPoll::new(1);
  let blocked_tree =
    PulseTree::new(Phase::new("initially_cancelled", Total::Unknown), stop);
  let mut ctx2: Context<u8> = Config::new()
    .with_encoder_config(config)
    .with_threads(1)
    .new_context()
    .unwrap();
  ctx2.set_pulse(how_far_along::Pulse::share(&blocked_tree).unwrap());

  for idx in 0..4 {
    send_indexed_frame(&mut ctx2, 64, 64, idx);
  }
  ctx2.flush();

  ctx2.set_pulse(SharedPulse::default());
  let packets = drain_available_packets(&mut ctx2);
  assert_eq!(packets.len(), 4);
  assert_eq!(stop_state.polls.load(Ordering::Acquire), 0);
  blocked_tree.finish(Outcome::Succeeded).unwrap();
}
