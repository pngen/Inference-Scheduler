// Copyright 2026 Summon Software Labs
// SPDX-License-Identifier: Apache-2.0
//
// Regression tests, one scenario for each group of corrected defects. A name on
// the command line runs that scenario alone.

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <windows.h>
#endif

#define main coordinator_main
#include "../src/coordinator_app.cpp"
#undef main

#include "persistence.hpp"
#include "test_util.hpp"

#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace {

std::shared_ptr<SimulatedClock> sim_clock() { return std::make_shared<SimulatedClock>(ClockTime{} + std::chrono::hours(1)); }
RequestSpec spec(std::uint64_t tenant = 1, double cost = 1.0) { return make_spec(TenantId(tenant), ModelIdentity(10), RequestPhase::Prefill, cost); }
WorkerRegistration worker(int units = 64) { return make_worker(WorkerId(1), WorkerBootId(1), units); }
RequestState state_of(const Scheduler& s, std::uint64_t id) { auto r = s.request_snapshot(RequestId(id)); return r.ok() ? r.value().state : RequestState::Created; }

CompletionReport report(const Scheduler& s, std::uint64_t id) {
  CompletionReport c;
  c.epoch = s.epoch(); c.worker = WorkerId(1); c.boot_id = WorkerBootId(1); c.request_id = RequestId(id);
  auto r = s.request_snapshot(RequestId(id));
  if (r.ok()) { c.attempt_id = r.value().attempt_id; c.generation = r.value().generation; }
  return c;
}
SchedulerConfig config(int batch = 1) {
  SchedulerConfig c = default_scheduler_config();
  c.batch.max_batch_size = batch; c.persist_recovery = true;
  return c;
}

void s_cancelled_reservation_leaves_the_queue_count() {
  Scheduler s(config(), sim_clock());
  s.register_worker(worker());
  for (std::uint64_t i = 1; i <= 3; ++i) s.submit(spec(), RequestId(i));
  s.plan_dispatch(RequestId(1));
  REQUIRE_OK(s.cancel(RequestId(1), CancellationReason::ClientRequested));
  REQUIRE(s.snapshot().tenants.at(0).queued == 2, "two requests of the tenant are still queued");
}

void s_earliest_deadline_first() {
  auto clock = sim_clock();
  Scheduler s(config(), clock);
  s.register_worker(worker());
  RequestSpec a = spec(), b = spec();
  a.deadline = Deadline::after(std::chrono::milliseconds(5000), clock->now());
  s.submit(a, RequestId(1));
  clock->advance(std::chrono::milliseconds(3000));
  b.deadline = Deadline::after(std::chrono::milliseconds(4000), clock->now());
  s.submit(b, RequestId(2));
  REQUIRE(s.plan_next_dispatch().value().request_id == RequestId(1), "the earlier deadline goes first");
}

void s_delays_and_fairness_are_reported() {
  auto clock = sim_clock();
  Scheduler s(config(), clock);
  s.register_worker(worker());
  s.submit(spec(), RequestId(1));
  clock->advance(std::chrono::milliseconds(30));
  s.plan_dispatch(RequestId(1));
  clock->advance(std::chrono::milliseconds(5));
  REQUIRE_OK(s.confirm_dispatch_start(report(s, 1)));
  REQUIRE(s.request_snapshot(RequestId(1)).value().queue_delay_ms == 30, "queue delay");
  const auto st = s.stats();
  REQUIRE(st.total_queue_delay_ms == 30 && st.total_dispatch_delay_ms == 5 && st.total_schedule_delay_ms == 35, "delay totals");
  const auto tenant = s.snapshot().tenants.at(0);
  REQUIRE(tenant.virtual_time > 0.0 && tenant.services_consumed == 1, "the tenant's share is shown");
}

void s_backpressure_is_reported() {
  auto cfg = config();
  cfg.admission.max_global_queued = 1;
  Scheduler s(cfg, sim_clock());
  s.submit(spec(), RequestId(1));
  s.submit(spec(), RequestId(2));
  bool event = false;
  for (const auto& e : s.drain_events()) event = event || e.type == "backpressure";
  REQUIRE(event && s.stats().backpressure_events == 1, "a deferred request is reported as backpressure");
}

void s_saturation_fractions_hold() {
  const auto admitted = [](const SchedulerConfig& cfg, std::string& reason) {
    Scheduler s(cfg, sim_clock());
    int n = 0;
    for (std::uint64_t i = 1; i <= 10; ++i) {
      const auto r = s.submit(spec(), RequestId(i));
      if (r.ok() && r.value().decision == AdmissionDecision::Admit) ++n;
      else if (r.ok()) reason = r.value().reason_code;
    }
    return n;
  };
  std::string reason;
  auto cfg = config();
  cfg.admission.max_global_admitted = 10;
  cfg.backpressure.admission_saturation_fraction = 0.5;
  REQUIRE(admitted(cfg, reason) == 5 && reason == "global_admission_saturated", "admission stops at its fraction");
  cfg = config();
  cfg.admission.max_global_queued = 10;
  cfg.backpressure.queue_saturation_fraction = 0.3;
  REQUIRE(admitted(cfg, reason) == 3 && reason == "global_queue_saturated", "the queue stops at its fraction");
}

void s_advertised_worker_limits_hold() {
  Scheduler s(config(16), sim_clock());
  WorkerRegistration w = worker();
  w.capability.batch.max_batch_size = 2;
  w.capability.memory_bytes_total = 1000;
  s.register_worker(w);
  for (std::uint64_t i = 1; i <= 5; ++i) s.submit(spec(), RequestId(i));
  auto d = s.plan_dispatch(RequestId(1));
  REQUIRE(d.ok() && d.value().batch_members.size() == 2, "the batch is no larger than the worker takes");
  RequestSpec big = spec();
  big.estimated_memory_bytes = 2000;
  auto ad = s.submit(big, RequestId(9));
  REQUIRE(ad.ok() && ad.value().decision != AdmissionDecision::Admit, "no worker has the memory");
}

void s_a_start_without_capacity_is_not_zero() {
  Scheduler s(config(), sim_clock());
  s.register_worker(worker(8));
  s.submit(spec(), RequestId(1));
  s.submit(spec(), RequestId(2));
  s.plan_dispatch(RequestId(1));
  REQUIRE_OK(s.confirm_dispatch_start(report(s, 1)));
  auto d = s.plan_dispatch(RequestId(2));
  REQUIRE(d.ok() && d.value().decision == DispatchDecision::Dispatch, "the worker still has seven units");
}

void s_a_state_file_keeps_the_work() {
  const std::string path = "is_regression_state.bin";
  Scheduler s(config(), sim_clock());
  WorkerRegistration w = worker();
  for (std::uint64_t i = 1; i <= 5000; ++i) w.capability.models.push_back(ModelIdentity(i));
  w.capability.batch.max_batch_size = 3;
  s.register_worker(w);
  RequestSpec r = spec();
  r.payload = "what to run"; r.locality.node = NodeId(7); r.warmth.model_warmth = 0.5f;
  s.submit(r, RequestId(1));
  s.submit(r, RequestId(2));
  s.plan_dispatch(RequestId(2));
  CompletionReport c = report(s, 2);
  c.status = CompletionStatus::Failed; c.failure_class = static_cast<FailureClass>(99);
  s.complete_attempt(c);
  REQUIRE_OK(s.persist(path));
  Scheduler back(config(), sim_clock());
  REQUIRE_OK(back.recover(path));
  auto got = back.request_spec(RequestId(1));
  REQUIRE(got.ok() && got.value().payload == "what to run" && got.value().locality.node == NodeId(7) && got.value().warmth.model_warmth == 0.5f, "the request is the one that was submitted");
  std::remove(path.c_str());
}

void s_finished_requests_are_bounded() {
  auto cfg = config();
  Scheduler s(cfg, sim_clock());
  s.register_worker(worker());
  RequestSpec late = spec();
  late.deadline = Deadline::at(ClockTime{});
  for (std::uint64_t i = 1; i <= 100010; ++i) s.submit(late, RequestId(i));
  REQUIRE(!s.request_snapshot(RequestId(1)).ok(), "the oldest record is gone");
  REQUIRE(s.request_snapshot(RequestId(100010)).ok(), "the newest is there");
}

struct Forgetful final : Executor {
  int calls = 0;
  std::string name() const override { return "forgetful"; }
  std::vector<WorkResult> run(const std::vector<WorkRequest>& batch) override {
    if (++calls == 1) return {};
    if (calls == 2) throw std::runtime_error("no device");
    return CpuExecutor().run(batch);
  }
};
void s_a_missing_result_is_a_failure() {
  Scheduler s(config(), sim_clock());
  s.register_worker(worker());
  s.submit(spec(), RequestId(1));
  LocalDriver driver(s, std::make_shared<Forgetful>(), {worker()});
  driver.run_until_idle(10);
  REQUIRE(state_of(s, 1) == RequestState::Completed, "the third attempt completes");
  REQUIRE(s.available_worker_capacity_units() == 64, "nothing is held");
}

void s_json_text_is_kept() {
  bool ok = true;
  const Json j = parse_json("\"a\\u00e9\\u20ac\\ud83d\\ude00\\n\"", ok);
  REQUIRE(ok && j.str == "a\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80\n", "escapes become UTF-8");
  ok = true; parse_json("\"\\ud83dx\"", ok);
  REQUIRE(!ok, "half a pair is refused");
  REQUIRE(dump_json(Json::string("a\nb")) == "\"a\\u000ab\"", "control characters are escaped");
}

void s_a_deadline_crosses_the_wire() {
  RequestSpec r = spec();
  r.deadline = Deadline::after(std::chrono::seconds(60), std::chrono::steady_clock::now());
  const RequestSpec got = spec_from_json(spec_to_json(r));
  const auto left = got.deadline.remaining(std::chrono::steady_clock::now());
  REQUIRE(got.deadline.valid() && left > std::chrono::seconds(50) && left <= std::chrono::seconds(60), "the time left is kept");
}

void s_an_unreadable_state_is_kept() {
  const std::string path = "is_regression_damaged.bin", text = "this is not a state file, but it is somebody's";
  { std::ofstream f(path, std::ios::binary); f << text; }
#ifdef IS_TEST_CLI
  const auto cli = [](const std::string& args) { return std::system(("\"\"" + std::string(IS_TEST_CLI) + "\" " + args + " > is_regression_out.txt\"").c_str()); };
  REQUIRE(cli("submit 1 10 -state " + path) != 0, "the command fails");
  std::string now;
  { std::ifstream f(path, std::ios::binary); now.assign(std::istreambuf_iterator<char>(f), {}); }
  REQUIRE(now == text, "and leaves the file alone");
  REQUIRE(cli("submit 1 10 -state no/such/folder/x.bin") != 0, "a state that cannot be saved is an error");
  std::remove("is_regression_out.txt");
#endif
#ifdef _WIN32
  HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
  REQUIRE(inference_scheduler::detail::read_persistence_file(path).error().code != ErrorCode::NotFound, "a file in use is not a missing file");
  std::thread release([h] { std::this_thread::sleep_for(std::chrono::milliseconds(200)); CloseHandle(h); });
  REQUIRE_OK(inference_scheduler::detail::write_persistence_file(path, "x"));
  release.join();
#endif
  std::remove(path.c_str());
  std::remove((path + ".tmp").c_str());
}

// ----- the coordinator, run in this process on the loopback address -----

struct Server {
  int port;
  std::atomic<int> exit_code{-1};
  std::thread thread;
  explicit Server(int p) : port(p) {
    thread = std::thread([this] {
      std::string name = "coordinator", host = "127.0.0.1", number = std::to_string(port), least = "0";
      char* argv[] = {name.data(), host.data(), number.data(), least.data()};
      exit_code = coordinator_main(4, argv);
    });
  }
  std::shared_ptr<FramedConnection> connect() const {
    for (int i = 0; i < 100; ++i) {
      auto c = FramedConnection::connect("127.0.0.1", port);
      if (c) return c;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::printf("  FAIL: no coordinator\n");
    std::_Exit(1);
  }
  ~Server() {
    { auto c = connect(); Json m = Json::object(); m["op"] = Json::string("shutdown"); send_json(c, m); recv_json(c); }
    for (int i = 0; i < 250 && exit_code < 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (exit_code != 0) { std::printf("  FAIL: the coordinator does not stop\n"); std::fflush(stdout); std::_Exit(1); }
    thread.join();
  }
};
Json message(const char* op) { Json m = Json::object(); m["op"] = Json::string(op); return m; }
Json ask(const std::shared_ptr<FramedConnection>& c, const Json& m) { send_json(c, m); return recv_json(c); }

std::shared_ptr<FramedConnection> fake_worker(const Server& s, const std::shared_ptr<FramedConnection>& client) {
  auto c = s.connect();
  Json m = message("register");
  m["worker"] = id_json(1); m["boot"] = id_json(1); m["units"] = Json::number(8); m["models"] = Json::array();
  send_json(c, m);
  for (int i = 0; i < 200 && ask(client, message("ready")).getnum("workers") < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  return c;
}
std::uint64_t submit(const std::shared_ptr<FramedConnection>& c, const RequestSpec& r) { Json m = spec_to_json(r); m["op"] = Json::string("submit"); return num_u64(ask(c, m), "request_id"); }
Json request(const char* op, std::uint64_t id) { Json m = message(op); m["request_id"] = id_json(id); return m; }

void s_a_silent_peer_holds_up_nobody() {
  Server server(29861);
  auto silent = server.connect();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  std::atomic<bool> answered{false};
  std::thread other([&] { auto c = server.connect(); answered = ask(c, message("ready")).getstr("op") == "ready_ack"; });
  for (int i = 0; i < 100 && !answered; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  if (!answered) { std::printf("  FAIL: the second client waits for the first\n"); std::fflush(stdout); std::_Exit(1); }
  other.join();
}

void s_a_worker_that_reports_nothing_holds_nothing() {
  Server server(29862);
  auto client = server.connect();
  auto w = fake_worker(server, client);
  RequestSpec r = spec();
  r.adapter = AdapterIdentity(77);
  const std::uint64_t id = submit(client, r);
  std::thread dispatch([&] { ask(client, request("dispatch", id)); });
  Json run = recv_json(w);
  REQUIRE(run.get("members") && num_u64(run.get("members")->arr.at(0), "adapter") == 77, "the worker is told the adapter");
  Json done = message("completed");
  done["batch_id"] = id_json(12345);  // an answer to something else does not end the wait
  send_json(w, done);
  done["batch_id"] = id_json(num_u64(run, "batch_id")); done["results"] = Json::array();
  send_json(w, done);
  dispatch.join();
  REQUIRE(static_cast<RequestState>(static_cast<int>(ask(client, request("request_info", id)).getnum("state"))) == RequestState::Queued, "the request is queued for another attempt");
}

void s_a_reconnected_worker_starts_empty() {
  Server server(29863);
  auto client = server.connect(), other = server.connect();
  auto first = fake_worker(server, client);
  const std::uint64_t id = submit(client, spec());
  std::atomic<bool> released{false};
  std::thread dispatch([&] { ask(client, request("dispatch", id)); released = true; });
  recv_json(first);
  auto second = fake_worker(server, other);  // the same worker and boot identity
  for (int i = 0; i < 100 && !released; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  if (!released) { std::printf("  FAIL: the dispatch waits on the old connection\n"); std::fflush(stdout); std::_Exit(1); }
  dispatch.join();
  REQUIRE(static_cast<RequestState>(static_cast<int>(ask(client, request("request_info", id)).getnum("state"))) == RequestState::Queued, "the request is queued again");
}

void s_large_payloads_do_not_cost_a_worker() {
  Server server(29864);
  auto client = server.connect();
  auto w = fake_worker(server, client);
  RequestSpec r = spec();
  r.payload.assign(3u * 1024u * 1024u, 'x');
  std::uint64_t id = 0;
  for (int i = 0; i < 8; ++i) id = submit(client, r);
  if (id != 0) ask(client, request("dispatch", id));
  REQUIRE(ask(client, message("ready")).getnum("workers") == 1 && ask(client, request("nonsense", 1)).getstr("op") == "error", "the worker is still there");
  r.payload.assign(100, 'x');
  REQUIRE(submit(client, r) != 0, "and takes work");
}

struct Scenario { const char* name; void (*run)(); };
const Scenario k_scenarios[] = {
    {"cancelled_reservation_leaves_the_queue_count", s_cancelled_reservation_leaves_the_queue_count},
    {"earliest_deadline_first", s_earliest_deadline_first},
    {"delays_and_fairness_are_reported", s_delays_and_fairness_are_reported},
    {"backpressure_is_reported", s_backpressure_is_reported},
    {"saturation_fractions_hold", s_saturation_fractions_hold},
    {"advertised_worker_limits_hold", s_advertised_worker_limits_hold},
    {"a_start_without_capacity_is_not_zero", s_a_start_without_capacity_is_not_zero},
    {"a_state_file_keeps_the_work", s_a_state_file_keeps_the_work},
    {"finished_requests_are_bounded", s_finished_requests_are_bounded},
    {"a_missing_result_is_a_failure", s_a_missing_result_is_a_failure},
    {"json_text_is_kept", s_json_text_is_kept},
    {"a_deadline_crosses_the_wire", s_a_deadline_crosses_the_wire},
    {"an_unreadable_state_is_kept", s_an_unreadable_state_is_kept},
    {"a_silent_peer_holds_up_nobody", s_a_silent_peer_holds_up_nobody},
    {"a_worker_that_reports_nothing_holds_nothing", s_a_worker_that_reports_nothing_holds_nothing},
    {"a_reconnected_worker_starts_empty", s_a_reconnected_worker_starts_empty},
    {"large_payloads_do_not_cost_a_worker", s_large_payloads_do_not_cost_a_worker},
};

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  int ran = 0;
  for (const Scenario& sc : k_scenarios) {
    if (!only.empty() && only != sc.name) continue;
    const int before = g_failures;
    sc.run();
    std::printf("  %s %s\n", g_failures == before ? "ok  " : "FAIL", sc.name);
    ++ran;
  }
  if (ran == 0) { std::printf("no such scenario: %s\n", only.c_str()); return 2; }
  return test_result("regression_test");
}
