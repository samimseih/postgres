# Copyright (c) 2026, PostgreSQL Global Development Group

# Tests for the min/max times of pg_stat_statements, which executions update
# in the shared entry directly rather than through pending statistics, so
# that readers see them, and min/max resets lose none of them, before the
# executions are flushed.

use strict;
use warnings FATAL => 'all';
use PostgreSQL::Test::Cluster;
use PostgreSQL::Test::Utils;
use Test::More;

my $node = PostgreSQL::Test::Cluster->new('main');
$node->init;
$node->append_conf(
	'postgresql.conf', qq{
shared_preload_libraries = 'pg_stat_statements'
pg_stat_statements.track_utility = off
});
$node->start;

$node->safe_psql('postgres', 'CREATE EXTENSION pg_stat_statements');

my $minmax_query = q{
SELECT calls, min_exec_time, max_exec_time FROM pg_stat_statements
WHERE query LIKE 'SELECT pg_sleep($1) AS minmax_test'};

# An established statement, flushed when the session ends.
$node->safe_psql('postgres', 'SELECT pg_sleep(0.01) AS minmax_test');
my ($calls) = split(/\|/, $node->safe_psql('postgres', $minmax_query));
is($calls, '1', 'statement tracked');

# An execution in a transaction, whose counts are not flushed yet, shows in
# the min/max times at once.
my $session = $node->background_psql('postgres');
$session->query_safe('SET stats_flush_in_transaction = off');
$session->query_safe('BEGIN');
$session->query_safe('SELECT pg_sleep(0.3) AS minmax_test');
my ($calls_before, $min_before, $max_before) =
  split(/\|/, $node->safe_psql('postgres', $minmax_query));
is($calls_before, '1', 'counts of the execution still pending');
cmp_ok($max_before, '>=', 300, 'max time shows the pending execution');
cmp_ok($min_before, '<', 300, 'min time kept');

# After a min/max reset and another execution in the same transaction, the
# min/max times are those of the executions after the reset.
$node->safe_psql('postgres', 'SELECT pg_stat_statements_reset(0, 0, 0, true)');
$session->query_safe('SELECT pg_sleep(0.05) AS minmax_test');
$session->query_safe('COMMIT');
$session->quit;

my ($calls_after, $min_after, $max_after) =
  split(/\|/, $node->safe_psql('postgres', $minmax_query));
is($calls_after, '3', 'all executions counted');
cmp_ok($min_after, '>=', 50, 'min time from after the reset');
cmp_ok($max_after, '<', 300, 'max time from after the reset');

$node->stop;

done_testing();
